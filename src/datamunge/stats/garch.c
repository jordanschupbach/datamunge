/** @file garch.c
 *  @brief ARCH-LM auxiliary regression, GARCH likelihood, constrained optimization and sandwich covariance. */
#include <datamunge/stats/garch.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/lbfgs.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const double two_pi = 2 * 3.141592653589793238462643383279502884;

/* ---- Scratch arrays: every temporary lives in a pool released at the end of a call. ---- */

typedef struct {
  void** items;
  size_t n, cap;
} Pool;

static void pool_release(Pool* p) {
  for (size_t i = 0; i < p->n; ++i) datamunge_free(p->items[i]);
  datamunge_free(p->items);
  p->items = NULL;
  p->n = p->cap = 0;
}

static datamunge_status no_memory(void) {
  datamunge_error(DATAMUNGE_NO_MEMORY, "garch: out of memory");
  return DATAMUNGE_NO_MEMORY;
}

/* Zeroed array of count doubles owned by the pool. */
static datamunge_status pool_doubles(Pool* p, size_t count, double** out) {
  if (count > SIZE_MAX / sizeof(double)) return no_memory();
  if (p->n == p->cap) {
    const size_t cap = p->cap ? 2 * p->cap : 32;
    void** items = (void**)datamunge_realloc(p->items, cap * sizeof *items);
    if (!items) return no_memory();
    p->items = items;
    p->cap = cap;
  }
  double* a = (double*)datamunge_calloc(count ? count : 1, sizeof(double));
  if (!a) return no_memory();
  p->items[p->n++] = a;
  *out = a;
  return DATAMUNGE_OK;
}

/* Zeroed rows x cols array owned by the pool. */
static datamunge_status pool_matrix(Pool* p, size_t rows, size_t cols, double** out) {
  if (cols && rows > SIZE_MAX / cols) return no_memory();
  return pool_doubles(p, rows * cols, out);
}

/* Inverse of a symmetric positive definite k x k matrix through its eigen decomposition; *singular
 * is set (and inv left unspecified) when a is not numerically positive definite. */
static datamunge_status spd_inverse(Pool* p, const double* a, size_t k, double* inv, int* singular) {
  double *values, *vectors;
  DATAMUNGE_TRY(pool_doubles(p, k, &values));
  DATAMUNGE_TRY(pool_matrix(p, k, k, &vectors));
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(a, k, k), values,
                                                     datamunge_mat_f64_of(vectors, k, k)));
  *singular = !(values[k - 1] > 1e-14 * fabs(values[0]));
  if (*singular) return DATAMUNGE_OK;
  memset(inv, 0, k * k * sizeof(double));
  for (size_t e = 0; e < k; ++e)
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) inv[i * k + j] += vectors[i * k + e] * vectors[j * k + e] / values[e];
  return DATAMUNGE_OK;
}

/* Model layout, data and workspaces shared by the likelihood routines and the objective. */
typedef struct {
  const double* y; /* data */
  size_t n;        /* observations */
  size_t p;        /* ARCH order */
  size_t q;        /* GARCH order */
  int has_mean;    /* whether mu is a parameter */
  double backcast; /* presample value */
  double mean0;    /* mean start */
  double scale;    /* mean scale */
  size_t k;        /* parameters */
  double* e2;      /* n squared residuals */
  double* s2;      /* n conditional variances */
  double* terms;   /* n likelihood terms (objective) */
  double* theta;   /* k natural parameters (objective) */
  double* z;       /* k shifted coordinates (gradient) */
  double* g;       /* k gradient values */
} Problem;

/* Total Gaussian log likelihood at natural parameters theta, with the n per-observation terms in
 * terms and the conditional variances in prob->s2. Returns -inf as soon as a variance is not
 * positive and finite; *filled (when not NULL) receives the number of variances computed. */
static double loglik_terms(Problem* prob, const double* theta, double* terms, size_t* filled) {
  const double* y = prob->y;
  const size_t n = prob->n, off = prob->has_mean ? 1 : 0;
  const double mu = prob->has_mean ? theta[0] : 0.0, omega = theta[off];
  double* e2 = prob->e2;
  double* s2 = prob->s2;
  double total = 0;
  for (size_t t = 0; t < n; ++t) {
    double v = omega;
    for (size_t i = 1; i <= prob->p; ++i) v += theta[off + i] * (t >= i ? e2[t - i] : prob->backcast);
    for (size_t j = 1; j <= prob->q; ++j) v += theta[off + prob->p + j] * (t >= j ? s2[t - j] : prob->backcast);
    if (!(v > 0) || !isfinite(v)) {
      if (filled) *filled = t;
      return -INFINITY;
    }
    const double e = y[t] - mu;
    e2[t] = e * e;
    s2[t] = v;
    terms[t] = -.5 * (log(two_pi) + log(v) + e2[t] / v);
    total += terms[t];
  }
  if (filled) *filled = n;
  return total;
}

/* Maps coordinates (mu scaled by the sample standard deviation, log omega, logits of the
 * coefficients) to natural parameters theta (k values). */
static void natural(const Problem* prob, const double* x, size_t nx, double* theta) {
  size_t at = 0, out = 0;
  if (prob->has_mean) {
    theta[out++] = prob->mean0 + prob->scale * x[at];
    ++at;
  }
  theta[out++] = exp(x[at++]);
  double peak = 0;
  for (size_t i = at; i < nx; ++i) peak = peak < x[i] ? x[i] : peak;
  double denom = exp(-peak);
  for (size_t i = at; i < nx; ++i) denom += exp(x[i] - peak);
  for (size_t i = at; i < nx; ++i) theta[out++] = exp(x[i] - peak) / denom;
}

/* Inverse of natural() for interior parameters. */
static void coordinates(const Problem* prob, const double* theta, size_t k, double* x) {
  size_t at = 0;
  if (prob->has_mean) {
    x[0] = (theta[0] - prob->mean0) / prob->scale;
    ++at;
  }
  x[at] = log(theta[at]);
  ++at;
  double slack = 1;
  for (size_t i = at; i < k; ++i) slack -= theta[i];
  for (size_t i = at; i < k; ++i) x[i] = log(theta[i] / slack);
}

/* Negative mean log likelihood in unconstrained coordinates, or 1e10 outside the domain. */
static double objective_value(Problem* prob, const double* x, size_t nx) {
  natural(prob, x, nx, prob->theta);
  const double ll = loglik_terms(prob, prob->theta, prob->terms, NULL);
  return isfinite(ll) ? -ll / (double)prob->n : 1e10;
}

static datamunge_status objective_evaluate(void* self, const double* x, size_t n, double* value) {
  *value = objective_value((Problem*)self, x, n);
  return DATAMUNGE_OK;
}

/* Central-difference gradient into prob->g. */
static void objective_gradient_into(Problem* prob, const double* x, size_t n) {
  double* z = prob->z;
  for (size_t i = 0; i < n; ++i) z[i] = x[i];
  for (size_t i = 0; i < n; ++i) {
    const double ax = fabs(x[i]);
    const double h = 1e-6 * (1.0 < ax ? ax : 1.0);
    z[i] = x[i] + h;
    const double up = objective_value(prob, z, n);
    z[i] = x[i] - h;
    const double down = objective_value(prob, z, n);
    z[i] = x[i];
    prob->g[i] = (up - down) / (2 * h);
  }
}

static datamunge_status objective_gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Problem* prob = (Problem*)self;
  objective_gradient_into(prob, x, n);
  *out = prob->g;
  *size = n;
  return DATAMUNGE_OK;
}

/* Central-difference Hessian (k x k) of the total log likelihood and n x k per-observation scores. */
static datamunge_status derivatives(Pool* pool, Problem* prob, const double* theta, double* hessian, double* scores) {
  const size_t k = prob->k, n = prob->n;
  double *h, *hs, *up, *down, *a, *b, *pp, *pm, *mp, *mm;
  DATAMUNGE_TRY(pool_doubles(pool, k, &h));
  DATAMUNGE_TRY(pool_doubles(pool, k, &hs));
  DATAMUNGE_TRY(pool_doubles(pool, n, &up));
  DATAMUNGE_TRY(pool_doubles(pool, n, &down));
  DATAMUNGE_TRY(pool_doubles(pool, k, &a));
  DATAMUNGE_TRY(pool_doubles(pool, k, &b));
  DATAMUNGE_TRY(pool_doubles(pool, k, &pp));
  DATAMUNGE_TRY(pool_doubles(pool, k, &pm));
  DATAMUNGE_TRY(pool_doubles(pool, k, &mp));
  DATAMUNGE_TRY(pool_doubles(pool, k, &mm));
  /* Steps eps^(1/4) max(|theta|, 0.1) for second differences and eps^(1/3) max(|theta|, 0.1) for scores. */
  for (size_t i = 0; i < k; ++i) {
    const double at = fabs(theta[i]);
    h[i] = 1.2e-4 * (at < .1 ? .1 : at);
    hs[i] = 6e-6 * (at < .1 ? .1 : at);
  }
  /* up and down keep their entries between calls: a likelihood that stops early leaves the rest stale. */
  memset(hessian, 0, k * k * sizeof(double));
  double* terms = prob->terms;
  const double f0 = loglik_terms(prob, theta, terms, NULL);
  const size_t bytes = k * sizeof(double);
  for (size_t i = 0; i < k; ++i) {
    memcpy(a, theta, bytes);
    memcpy(b, theta, bytes);
    a[i] += hs[i];
    b[i] -= hs[i];
    (void)loglik_terms(prob, a, up, NULL);
    (void)loglik_terms(prob, b, down, NULL);
    for (size_t t = 0; t < n; ++t) scores[t * k + i] = (up[t] - down[t]) / (2 * hs[i]);
    memcpy(a, theta, bytes);
    memcpy(b, theta, bytes);
    a[i] += h[i];
    b[i] -= h[i];
    for (size_t j = i; j < k; ++j) {
      double v;
      if (i == j) {
        const double fa = loglik_terms(prob, a, terms, NULL);
        const double fb = loglik_terms(prob, b, terms, NULL);
        v = (fa - 2 * f0 + fb) / (h[i] * h[i]);
      } else {
        memcpy(pp, theta, bytes);
        memcpy(pm, theta, bytes);
        memcpy(mp, theta, bytes);
        memcpy(mm, theta, bytes);
        pp[i] += h[i];
        pp[j] += h[j];
        pm[i] += h[i];
        pm[j] -= h[j];
        mp[i] -= h[i];
        mp[j] += h[j];
        mm[i] -= h[i];
        mm[j] -= h[j];
        const double fpp = loglik_terms(prob, pp, terms, NULL);
        const double fpm = loglik_terms(prob, pm, terms, NULL);
        const double fmp = loglik_terms(prob, mp, terms, NULL);
        const double fmm = loglik_terms(prob, mm, terms, NULL);
        v = (fpp - fpm - fmp + fmm) / (4 * h[i] * h[j]);
      }
      hessian[i * k + j] = hessian[j * k + i] = v;
    }
  }
  return DATAMUNGE_OK;
}

/* Whether natural parameters satisfy positivity and stationarity. */
static int feasible(const Problem* prob, const double* theta) {
  const size_t off = prob->has_mean ? 1 : 0;
  if (!(theta[off] > 0)) return 0;
  double s = 0;
  for (size_t i = off + 1; i < prob->k; ++i) {
    if (!(theta[i] >= 0)) return 0;
    s += theta[i];
  }
  return s < 1;
}

static datamunge_status arch_lm(Pool* pool, const double* residuals, size_t n, size_t lags, size_t ddof,
                                datamunge_stats_ArchLmTest* out) {
  if (lags == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arch_lm_test: need at least one lag");
  if (n < 2 * lags + 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arch_lm_test: too few observations for the lags");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(residuals[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arch_lm_test: residuals must be finite");
  const size_t m = n - lags, k = lags + 1;
  double *gram, *xty, *yv, *rows, *inv, *coef;
  DATAMUNGE_TRY(pool_matrix(pool, k, k, &gram));
  DATAMUNGE_TRY(pool_doubles(pool, k, &xty));
  DATAMUNGE_TRY(pool_doubles(pool, m, &yv));
  DATAMUNGE_TRY(pool_matrix(pool, m, k, &rows));
  for (size_t t = 0; t < m; ++t) {
    double* row = rows + t * k;
    const double e = residuals[t + lags];
    yv[t] = e * e;
    row[0] = 1;
    for (size_t l = 1; l <= lags; ++l) {
      const double f = residuals[t + lags - l];
      row[l] = f * f;
    }
    for (size_t a = 0; a < k; ++a) {
      xty[a] += row[a] * yv[t];
      for (size_t b = 0; b < k; ++b) gram[a * k + b] += row[a] * row[b];
    }
  }
  int singular = 0;
  DATAMUNGE_TRY(pool_matrix(pool, k, k, &inv));
  DATAMUNGE_TRY(spd_inverse(pool, gram, k, inv, &singular));
  if (singular) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "garch: singular information matrix");
  DATAMUNGE_TRY(pool_doubles(pool, k, &coef));
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b) coef[a] += inv[a * k + b] * xty[b];
  double mean = 0;
  for (size_t t = 0; t < m; ++t) mean += yv[t] / (double)m;
  double ssr = 0, tss = 0;
  for (size_t t = 0; t < m; ++t) {
    double f = 0;
    for (size_t a = 0; a < k; ++a) f += rows[t * k + a] * coef[a];
    ssr += (yv[t] - f) * (yv[t] - f);
    tss += (yv[t] - mean) * (yv[t] - mean);
  }
  if (!(tss > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arch_lm_test: squared residuals are constant");
  const double r2 = 1 - ssr / tss, L = (double)lags, md = (double)m;
  datamunge_stats_ArchLmTest r;
  r.lags = lags;
  r.observations = m;
  r.lm = (md - (double)ddof) * r2;
  r.lm_p_value = datamunge_random_gamma_probability(.5L * (long double)r.lm, .5 * L, 0);
  const double df2 = md - L - 1;
  r.f = (r2 / L) / ((1 - r2) / df2);
  DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(.5 * df2, .5 * L, df2 / (df2 + L * r.f), &r.f_p_value));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_arch_lm_test(const double* residuals, size_t n, size_t lags, size_t ddof,
                                              datamunge_stats_ArchLmTest* out) {
  Pool pool = {NULL, 0, 0};
  const datamunge_status st = arch_lm(&pool, residuals, n, lags, ddof, out);
  pool_release(&pool);
  return st;
}

void datamunge_stats_GarchFit_clear(datamunge_stats_GarchFit* fit) {
  if (!fit) return;
  datamunge_free(fit->alpha);
  datamunge_free(fit->beta);
  datamunge_free(fit->parameters);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->classical_standard_errors);
  datamunge_free(fit->residuals);
  datamunge_free(fit->conditional_variance);
  datamunge_free(fit->standardized_residuals);
  memset(fit, 0, sizeof *fit);
}

/* Library-allocated copy of count doubles (zeroed when a is NULL). */
static double* export_copy(const double* a, size_t count) {
  double* out = (double*)datamunge_calloc(count ? count : 1, sizeof(double));
  if (out && a && count) memcpy(out, a, count * sizeof(double));
  return out;
}

static datamunge_status garch(Pool* pool, const double* y, size_t n, datamunge_stats_GarchOptions options,
                              datamunge_stats_GarchFit* out) {
  const size_t p = options.arch_order, q = options.garch_order;
  const int has_mean = options.mean == DATAMUNGE_STATS_GARCH_MEAN_CONSTANT;
  if (p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_garch: arch_order must be positive");
  for (size_t t = 0; t < n; ++t)
    if (!isfinite(y[t])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_garch: data must be finite");
  const size_t k = (size_t)has_mean + 1 + p + q;
  if (n < 10 + k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_garch: too few observations");
  double ybar = 0;
  for (size_t t = 0; t < n; ++t) ybar += y[t];
  ybar /= (double)n;
  const double center = has_mean ? ybar : 0.0;
  double var = 0;
  for (size_t t = 0; t < n; ++t) var += (y[t] - center) * (y[t] - center) / (double)n;
  if (!(var > 1e-14 * (center * center + 1e-300)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_garch: data have no variation");
  /* arch's backcast: exponentially weighted mean of the first min(75, n) squared starting residuals. */
  const size_t tau = n < 75 ? n : 75;
  double wsum = 0, back = 0, w = 1;
  for (size_t t = 0; t < tau; ++t) {
    back += w * (y[t] - center) * (y[t] - center);
    wsum += w;
    w *= .94;
  }
  Problem prob;
  memset(&prob, 0, sizeof prob);
  prob.y = y;
  prob.n = n;
  prob.p = p;
  prob.q = q;
  prob.has_mean = has_mean;
  prob.backcast = back / wsum;
  prob.mean0 = center;
  prob.scale = sqrt(var / (double)n);
  prob.k = k;
  DATAMUNGE_TRY(pool_doubles(pool, n, &prob.e2));
  DATAMUNGE_TRY(pool_doubles(pool, n, &prob.s2));
  DATAMUNGE_TRY(pool_doubles(pool, n, &prob.terms));
  DATAMUNGE_TRY(pool_doubles(pool, k, &prob.theta));
  DATAMUNGE_TRY(pool_doubles(pool, k, &prob.z));
  DATAMUNGE_TRY(pool_doubles(pool, k, &prob.g));
  const datamunge_optim_DifferentiableFunction function = {&prob, objective_evaluate, objective_gradient};

  /* Several starting persistence splits; keep the best optimum. */
  static const double splits[4][2] = {{.05, .9}, {.1, .8}, {.2, .6}, {.3, .3}};
  double *best_theta, *theta, *x;
  DATAMUNGE_TRY(pool_doubles(pool, k, &best_theta));
  DATAMUNGE_TRY(pool_doubles(pool, k, &theta));
  DATAMUNGE_TRY(pool_doubles(pool, k, &x));
  int have_best = 0, converged = 0;
  double best = INFINITY;
  for (size_t s = 0; s < 4; ++s) {
    const double a0 = splits[s][0], b0 = splits[s][1];
    const double sa = q == 0 ? (a0 + b0 < .5 ? a0 + b0 : .5) : a0, sb = q == 0 ? 0.0 : b0;
    size_t at = 0;
    if (has_mean) theta[at++] = center;
    theta[at++] = var * (1 - sa - sb);
    for (size_t i = 0; i < p; ++i) theta[at++] = sa / (double)p;
    for (size_t j = 0; j < q; ++j) theta[at++] = sb / (double)q;
    coordinates(&prob, theta, k, x);
    datamunge_optim_LBFGSOptions controls = datamunge_optim_LBFGSOptions_default();
    controls.max_iterations = options.max_iterations;
    controls.tolerance = 1e-10;
    double value = 0;
    DATAMUNGE_TRY(datamunge_optim_LBFGS_optimize(&controls, &function, x, k, &value));
    if (value < best) {
      best = value;
      have_best = 1;
      natural(&prob, x, k, best_theta);
      objective_gradient_into(&prob, x, k);
      double g = 0;
      for (size_t i = 0; i < k; ++i) {
        const double av = fabs(prob.g[i]);
        g = g < av ? av : g;
      }
      converged = g < 1e-5;
    }
  }
  if (!have_best) /* every optimum was NaN; the C++ original indexed an empty vector here */
    for (size_t i = 0; i < k; ++i) best_theta[i] = NAN;

  /* Newton refinement on the natural parameters while the step stays feasible and improves. */
  const double nd = (double)n;
  double *hess, *scores, *neg, *inv, *grad, *step, *trial;
  DATAMUNGE_TRY(pool_matrix(pool, k, k, &hess));
  DATAMUNGE_TRY(pool_matrix(pool, n, k, &scores));
  DATAMUNGE_TRY(pool_matrix(pool, k, k, &neg));
  DATAMUNGE_TRY(pool_matrix(pool, k, k, &inv));
  DATAMUNGE_TRY(pool_doubles(pool, k, &grad));
  DATAMUNGE_TRY(pool_doubles(pool, k, &step));
  DATAMUNGE_TRY(pool_doubles(pool, k, &trial));
  double ll = loglik_terms(&prob, best_theta, prob.terms, NULL);
  for (int it = 0; it < 20; ++it) {
    Pool scratch = {NULL, 0, 0};
    datamunge_status st = derivatives(&scratch, &prob, best_theta, hess, scores);
    int singular = 0;
    if (st == DATAMUNGE_OK) {
      for (size_t i = 0; i < k * k; ++i) neg[i] = -hess[i];
      st = spd_inverse(&scratch, neg, k, inv, &singular);
    }
    pool_release(&scratch);
    if (st != DATAMUNGE_OK) return st;
    if (singular) break;
    memset(grad, 0, k * sizeof(double));
    memset(step, 0, k * sizeof(double));
    for (size_t t = 0; t < n; ++t)
      for (size_t i = 0; i < k; ++i) grad[i] += scores[t * k + i];
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) step[i] += inv[i * k + j] * grad[j];
    int improved = 0;
    for (double s = 1; s > 1e-3; s /= 2) {
      memcpy(trial, best_theta, k * sizeof(double));
      for (size_t i = 0; i < k; ++i) trial[i] += s * step[i];
      if (!feasible(&prob, trial)) continue;
      const double v = loglik_terms(&prob, trial, prob.terms, NULL);
      if (v > ll) {
        improved = v - ll > 1e-12;
        ll = v;
        memcpy(best_theta, trial, k * sizeof(double));
        break;
      }
    }
    if (!improved) break;
    converged = 1;
  }

  datamunge_stats_GarchFit fit;
  memset(&fit, 0, sizeof fit);
  fit.arch_order = p;
  fit.garch_order = q;
  fit.parameter_count = k;
  fit.observations = n;
  fit.parameters = export_copy(best_theta, k);
  fit.alpha = export_copy(NULL, p);
  fit.beta = export_copy(NULL, q);
  fit.standard_errors = export_copy(NULL, k);
  fit.classical_standard_errors = export_copy(NULL, k);
  fit.residuals = export_copy(NULL, n);
  fit.conditional_variance = export_copy(NULL, n);
  fit.standardized_residuals = export_copy(NULL, n);
  if (!fit.parameters || !fit.alpha || !fit.beta || !fit.standard_errors || !fit.classical_standard_errors ||
      !fit.residuals || !fit.conditional_variance || !fit.standardized_residuals) {
    datamunge_stats_GarchFit_clear(&fit);
    return no_memory();
  }
  size_t at = 0;
  fit.mu = has_mean ? best_theta[at++] : 0.0;
  fit.omega = best_theta[at++];
  for (size_t i = 0; i < p; ++i) fit.alpha[i] = best_theta[at++];
  for (size_t j = 0; j < q; ++j) fit.beta[j] = best_theta[at++];
  fit.persistence = 0;
  for (size_t i = 0; i < p; ++i) fit.persistence += fit.alpha[i];
  for (size_t j = 0; j < q; ++j) fit.persistence += fit.beta[j];
  fit.unconditional_variance = fit.omega / (1 - fit.persistence);
  fit.backcast = prob.backcast;
  size_t filled = 0;
  fit.log_likelihood = loglik_terms(&prob, best_theta, prob.terms, &filled);
  for (size_t t = 0; t < n; ++t) fit.conditional_variance[t] = t < filled ? prob.s2[t] : NAN;
  const double kd = (double)k;
  fit.aic = -2 * fit.log_likelihood + 2 * kd;
  fit.bic = -2 * fit.log_likelihood + kd * log(nd);
  for (size_t t = 0; t < n; ++t) {
    fit.residuals[t] = y[t] - fit.mu;
    fit.standardized_residuals[t] = fit.residuals[t] / sqrt(fit.conditional_variance[t]);
  }
  fit.converged = converged;
  /* Covariances: classical H^{-1}/n and sandwich H^{-1} J H^{-1}/n with H, J per observation (as arch). */
  for (size_t i = 0; i < k; ++i) fit.standard_errors[i] = fit.classical_standard_errors[i] = NAN;
  datamunge_status st = derivatives(pool, &prob, best_theta, hess, scores);
  double *hm = NULL, *hi = NULL, *mean = NULL, *jm = NULL;
  int singular = 0;
  if (st == DATAMUNGE_OK) st = pool_matrix(pool, k, k, &hm);
  if (st == DATAMUNGE_OK) st = pool_matrix(pool, k, k, &hi);
  if (st == DATAMUNGE_OK) st = pool_doubles(pool, k, &mean);
  if (st == DATAMUNGE_OK) st = pool_matrix(pool, k, k, &jm);
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) hm[i * k + j] = -hess[i * k + j] / nd;
    st = spd_inverse(pool, hm, k, hi, &singular);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_stats_GarchFit_clear(&fit);
    return st;
  }
  if (!singular) { /* otherwise (boundary or flat optimum) the standard errors stay NaN */
    for (size_t t = 0; t < n; ++t)
      for (size_t i = 0; i < k; ++i) mean[i] += scores[t * k + i] / nd;
    for (size_t t = 0; t < n; ++t)
      for (size_t a = 0; a < k; ++a)
        for (size_t b = 0; b < k; ++b)
          jm[a * k + b] += (scores[t * k + a] - mean[a]) * (scores[t * k + b] - mean[b]) / (nd - 1);
    for (size_t i = 0; i < k; ++i) {
      fit.classical_standard_errors[i] = sqrt(hi[i * k + i] / nd);
      double s = 0;
      for (size_t a = 0; a < k; ++a)
        for (size_t b = 0; b < k; ++b) s += hi[i * k + a] * jm[a * k + b] * hi[b * k + i];
      fit.standard_errors[i] = sqrt(s / nd);
    }
  }
  *out = fit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_garch(const double* y, size_t n, datamunge_stats_GarchOptions options,
                                           datamunge_stats_GarchFit* out) {
  memset(out, 0, sizeof *out);
  Pool pool = {NULL, 0, 0};
  const datamunge_status st = garch(&pool, y, n, options, out);
  pool_release(&pool);
  return st;
}

datamunge_status datamunge_stats_forecast_garch_variance(double omega, const double* alpha, size_t p,
                                                         const double* beta, size_t q, const double* residuals,
                                                         size_t n, const double* conditional_variance,
                                                         size_t variance_count, double backcast, size_t horizon,
                                                         double* out) {
  if (horizon == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_garch_variance: horizon must be positive");
  if (q > 0 && n > 0 && variance_count < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "forecast_garch_variance: fewer conditional variances than residuals");
  /* e2 and s2 are the known values followed by the forecasts (E[e^2] = sigma^2 in the future). */
  for (size_t h = 0; h < horizon; ++h) {
    const size_t now = n + h;
    double v = omega;
    for (size_t i = 1; i <= p; ++i) {
      double e2 = backcast;
      if (now >= i) e2 = now - i < n ? residuals[now - i] * residuals[now - i] : out[now - i - n];
      v += alpha[i - 1] * e2;
    }
    for (size_t j = 1; j <= q; ++j) {
      double s2 = backcast;
      if (now >= j) s2 = now - j < n ? conditional_variance[now - j] : out[now - j - n];
      v += beta[j - 1] * s2;
    }
    out[h] = v;
  }
  return DATAMUNGE_OK;
}
