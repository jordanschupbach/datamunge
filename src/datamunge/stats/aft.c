/** @file aft.c
 *  @brief Parametric accelerated failure time models by damped Newton-Raphson. */
#include <datamunge/stats/aft.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static const double kPi = 3.141592653589793;
static const double kSqrt2 = 1.4142135623730951;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "fit_aft: out of memory"); }
static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }

static double softplus(double w) { return w > 0 ? w + log1p(exp(-w)) : log1p(exp(w)); }

typedef struct {
  double log_f, f, df, S, log_S, log_F, g, dg, h, dh, k, dk;
} Point;

static Point at(datamunge_stats_AftDistribution d, double w) {
  Point p;
  memset(&p, 0, sizeof p);
  switch (d) {
    case DATAMUNGE_STATS_AFT_WEIBULL:
    case DATAMUNGE_STATS_AFT_EXPONENTIAL: {
      const double e = exp(w);
      p.log_f = w - e;
      p.f = exp(p.log_f);
      p.df = p.f * (1 - e);
      p.log_S = -e;
      p.S = exp(-e);
      const double F = -expm1(-e);
      p.log_F = log(F);
      p.g = 1 - e;
      p.dg = -e;
      p.h = -e;
      p.dh = -e;
      p.k = p.f / F;
      p.dk = (p.df * F - p.f * p.f) / (F * F);
      break;
    }
    case DATAMUNGE_STATS_AFT_LOGLOGISTIC: {
      const double F = 1 / (1 + exp(-w)), S = 1 / (1 + exp(w));
      p.log_S = -softplus(w);
      p.log_F = -softplus(-w);
      p.log_f = p.log_S + p.log_F;
      p.f = F * S;
      p.df = p.f * (S - F);
      p.S = S;
      p.g = S - F;
      p.dg = -2 * p.f;
      p.h = -F;
      p.dh = -p.f;
      p.k = S;
      p.dk = -p.f;
      break;
    }
    case DATAMUNGE_STATS_AFT_LOGNORMAL: {
      p.log_f = -w * w / 2 - 0.5 * log(2 * kPi);
      p.f = exp(p.log_f);
      p.df = -w * p.f;
      p.S = 0.5 * erfc(w / kSqrt2);
      const double F = 0.5 * erfc(-w / kSqrt2);
      p.log_S = log(p.S);
      p.log_F = log(F);
      p.g = -w;
      p.dg = -1;
      p.h = -p.f / p.S;
      p.dh = -w * p.h - p.h * p.h;
      p.k = p.f / F;
      p.dk = -w * p.k - p.k * p.k;
      break;
    }
  }
  return p;
}

typedef struct {
  double value, e, s, ee, es, ss;
} Contribution;

static void from(Contribution* c, double sigma, double v, double g, double dg, double z) {
  c->value = v;
  c->e = -g / sigma;
  c->s = -g * z;
  c->ee = dg / (sigma * sigma);
  c->es = (dg * z + g) / sigma;
  c->ss = dg * z * z + g * z;
}

static void pieces(const Point* p, double z, double sigma, double out[5]) {
  out[0] = p->f / sigma;
  out[1] = p->f * z;
  out[2] = -p->df / (sigma * sigma);
  out[3] = -(p->df * z + p->f) / sigma;
  out[4] = -(p->df * z * z + p->f * z);
}

/* Returns 0, or 1 when an interval probability underflowed. */
static int contribution(datamunge_stats_AftDistribution d, const datamunge_stats_CensoredTime* t, double eta,
                        double sigma, Contribution* c) {
  memset(c, 0, sizeof *c);
  if (t->lower == t->upper) {
    const double z = (log(t->lower) - eta) / sigma;
    const Point p = at(d, z);
    from(c, sigma, p.log_f - log(sigma) - log(t->lower), p.g, p.dg, z);
    c->s -= 1;
  } else if (isinf(t->upper)) {
    const double z = (log(t->lower) - eta) / sigma;
    const Point p = at(d, z);
    from(c, sigma, p.log_S, p.h, p.dh, z);
  } else if (t->lower == 0) {
    const double z = (log(t->upper) - eta) / sigma;
    const Point p = at(d, z);
    from(c, sigma, p.log_F, p.k, p.dk, z);
  } else {
    const double zl = (log(t->lower) - eta) / sigma, zu = (log(t->upper) - eta) / sigma;
    const Point l = at(d, zl), u = at(d, zu);
    double a[5], b[5];
    pieces(&l, zl, sigma, a);
    pieces(&u, zu, sigma, b);
    const double D = l.S - u.S;
    if (!(D > 0)) return 1;
    const double De = a[0] - b[0], Ds = a[1] - b[1];
    c->value = log(D);
    c->e = De / D;
    c->s = Ds / D;
    c->ee = (a[2] - b[2]) / D - c->e * c->e;
    c->es = (a[3] - b[3]) / D - c->e * c->s;
    c->ss = (a[4] - b[4]) / D - c->s * c->s;
  }
  return 0;
}

typedef struct {
  double value;
  double* grad; /* m */
  double* hess; /* m x m */
} Evaluation;

/* Returns 0, or 1 on interval underflow. */
static int evaluate(datamunge_stats_AftDistribution d, const datamunge_stats_CensoredTime* times, size_t n,
                    datamunge_cmat_f64 x, const double* theta, size_t m, int fixed_scale, Evaluation* e) {
  const size_t q = x.cols;
  const double sigma = fixed_scale ? 1.0 : exp(theta[q]);
  e->value = 0;
  for (size_t a = 0; a < m; ++a) e->grad[a] = 0.0;
  for (size_t a = 0; a < m * m; ++a) e->hess[a] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double eta = 0;
    for (size_t a = 0; a < q; ++a) eta += AT(x, i, a) * theta[a];
    Contribution c;
    if (contribution(d, &times[i], eta, sigma, &c)) return 1;
    e->value += c.value;
    for (size_t a = 0; a < q; ++a) {
      e->grad[a] += c.e * AT(x, i, a);
      for (size_t b = 0; b <= a; ++b) e->hess[a * m + b] += c.ee * AT(x, i, a) * AT(x, i, b);
      if (!fixed_scale) e->hess[q * m + a] += c.es * AT(x, i, a);
    }
    if (!fixed_scale) {
      e->grad[q] += c.s;
      e->hess[q * m + q] += c.ss;
    }
  }
  for (size_t a = 0; a < m; ++a)
    for (size_t b = 0; b < a; ++b) e->hess[b * m + a] = e->hess[a * m + b];
  return 0;
}

static datamunge_status underflow(void) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_aft: interval probability underflowed");
}

static datamunge_status cholesky(const double* a, size_t m, double* L, int* ok) {
  for (size_t i = 0; i < m * m; ++i) L[i] = 0.0;
  *ok = 0;
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, m, m), datamunge_mat_f64_of(L, m, m), ok);
}

static datamunge_status solve(const double* L, size_t m, int ok, const double* b, double* x) {
  for (size_t i = 0; i < m; ++i) x[i] = 0.0;
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), ok, datamunge_cvec_f64_of(b, m),
                                                          datamunge_vec_f64_of(x, m));
}

/* Maximizes over theta (q + 1 values, the last log sigma unless fixed); *m receives the length. On success
 * theta and current hold the final iterate. Buffers are sized for q + 1 parameters. */
static datamunge_status maximize(datamunge_stats_AftDistribution d, const datamunge_stats_CensoredTime* times, size_t n,
                                 datamunge_cmat_f64 x, const datamunge_stats_AftOptions* options, double* theta,
                                 size_t* m_out, Evaluation* current, size_t* iterations, int* converged) {
  const size_t q = x.cols, cap = q + 1;
  const int fixed = d == DATAMUNGE_STATS_AFT_EXPONENTIAL;
  double* y = dalloc(n);
  double* xtx = dalloc(q * q);
  double* xty = dalloc(q);
  double* L = dalloc(cap * cap);
  double* information = dalloc(cap * cap);
  double* damped = dalloc(cap * cap);
  double* step = dalloc(cap);
  double* candidate = dalloc(cap);
  Evaluation trial = {0, dalloc(cap), dalloc(cap * cap)};
  datamunge_status st = DATAMUNGE_OK;
  if (!y || !xtx || !xty || !L || !information || !damped || !step || !candidate || !trial.grad || !trial.hess) {
    st = no_memory();
    goto done;
  }
  /* Start: least squares of a representative log time on the design. */
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_CensoredTime* t = &times[i];
    y[i] = log(t->lower == 0 ? t->upper : isinf(t->upper) ? t->lower : sqrt(t->lower * t->upper));
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < q; ++a) {
      xty[a] += AT(x, i, a) * y[i];
      for (size_t b = 0; b < q; ++b) xtx[a * q + b] += AT(x, i, a) * AT(x, i, b);
    }
  int ok = 0;
  if ((st = cholesky(xtx, q, L, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_aft: covariates are collinear");
    goto done;
  }
  if ((st = solve(L, q, ok, xty, theta)) != DATAMUNGE_OK) goto done;
  double rss = 0;
  for (size_t i = 0; i < n; ++i) {
    double r = y[i];
    for (size_t a = 0; a < q; ++a) r -= AT(x, i, a) * theta[a];
    rss += r * r;
  }
  size_t m = q;
  if (!fixed) {
    const double sd = sqrt(rss / (double)n);
    theta[q] = log(sd < 1e-3 ? 1e-3 : sd);
    m = q + 1;
  }
  *m_out = m;
  if (evaluate(d, times, n, x, theta, m, fixed, current)) {
    st = underflow();
    goto done;
  }
  if (!isfinite(current->value)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_aft: starting values give a nonfinite likelihood");
    goto done;
  }
  *iterations = 0;
  *converged = 0;
  while (*iterations < options->max_iterations) {
    for (size_t a = 0; a < m * m; ++a) information[a] = -current->hess[a];
    double ridge = 0;
    if ((st = cholesky(information, m, L, &ok)) != DATAMUNGE_OK) goto done;
    while (!ok) {
      double trace = 0;
      for (size_t a = 0; a < m; ++a) trace += fabs(information[a * m + a]);
      ridge = ridge == 0 ? 1e-6 * (trace / (double)m + 1) : ridge * 10;
      memcpy(damped, information, m * m * sizeof *damped);
      for (size_t a = 0; a < m; ++a) damped[a * m + a] += ridge;
      if ((st = cholesky(damped, m, L, &ok)) != DATAMUNGE_OK) goto done;
    }
    if ((st = solve(L, m, ok, current->grad, step)) != DATAMUNGE_OK) goto done;
    double scale = 1;
    for (int halving = 0;; ++halving) {
      for (size_t a = 0; a < m; ++a) candidate[a] = theta[a] + scale * step[a];
      const int good = !evaluate(d, times, n, x, candidate, m, fixed, &trial);
      if (good && isfinite(trial.value) && trial.value >= current->value - 1e-12 * fabs(current->value)) break;
      if (halving == 40) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_aft: step halving failed to improve the likelihood");
        goto done;
      }
      scale /= 2;
    }
    const double change = fabs(trial.value - current->value) / (fabs(trial.value) + 1e-10);
    memcpy(theta, candidate, m * sizeof *theta);
    const Evaluation swap = *current;
    *current = trial;
    trial = swap;
    ++*iterations;
    if (change <= options->tolerance && ridge == 0) {
      *converged = 1;
      break;
    }
  }
done:
  datamunge_free(y);
  datamunge_free(xtx);
  datamunge_free(xty);
  datamunge_free(L);
  datamunge_free(information);
  datamunge_free(damped);
  datamunge_free(step);
  datamunge_free(candidate);
  datamunge_free(trial.grad);
  datamunge_free(trial.hess);
  return st;
}

static datamunge_status error_quantile(datamunge_stats_AftDistribution d, double p, double* out) {
  switch (d) {
    case DATAMUNGE_STATS_AFT_LOGNORMAL:
      return datamunge_random_normal_quantile(p, 0.0, 1.0, out);
    case DATAMUNGE_STATS_AFT_LOGLOGISTIC:
      *out = log(p / (1 - p));
      return DATAMUNGE_OK;
    default:
      *out = log(-log1p(-p));
      return DATAMUNGE_OK;
  }
}

datamunge_status datamunge_stats_aft_predict_quantile(datamunge_stats_AftDistribution distribution,
                                                      const double* coefficients, size_t coefficient_count, double scale,
                                                      const double* covariates, size_t covariate_count, double p,
                                                      double* out) {
  if (covariate_count + 1 != coefficient_count || !(p > 0 && p < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AftFit::predict_quantile: invalid covariates or probability");
  double eta = coefficients[0];
  for (size_t a = 0; a < covariate_count; ++a) eta += coefficients[a + 1] * covariates[a];
  double e = 0;
  const datamunge_status st = error_quantile(distribution, p, &e);
  if (st != DATAMUNGE_OK) return st;
  *out = exp(eta + scale * e);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_aft_predict_survival(datamunge_stats_AftDistribution distribution,
                                                      const double* coefficients, size_t coefficient_count, double scale,
                                                      double time, const double* covariates, size_t covariate_count,
                                                      double* out) {
  if (covariate_count + 1 != coefficient_count || !(time > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AftFit::predict_survival: invalid covariates or time");
  double eta = coefficients[0];
  for (size_t a = 0; a < covariate_count; ++a) eta += coefficients[a + 1] * covariates[a];
  *out = at(distribution, (log(time) - eta) / scale).S;
  return DATAMUNGE_OK;
}

void datamunge_stats_AftFit_clear(datamunge_stats_AftFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->covariance);
  datamunge_free(fit->time_ratios);
  datamunge_free(fit->time_ratio_lower);
  datamunge_free(fit->time_ratio_upper);
  memset(fit, 0, sizeof *fit);
}

static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

datamunge_status datamunge_stats_fit_aft(const datamunge_stats_CensoredTime* times, size_t n,
                                         datamunge_cmat_f64 covariates, const datamunge_stats_AftOptions* options,
                                         datamunge_stats_AftFit* out) {
  memset(out, 0, sizeof *out);
  out->scale = 1;
  out->p_value = 1;
  const size_t p = covariates.cols;
  if (n == 0 || covariates.rows != n) return invalid("fit_aft: need one covariate row per time");
  if (!(options->confidence > 0 && options->confidence < 1)) return invalid("fit_aft: confidence must be in (0, 1)");
  int informative = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_stats_CensoredTime* t = &times[i];
    const int valid = isfinite(t->lower) && t->lower >= 0 && t->upper >= t->lower && !isnan(t->upper) &&
                      (t->lower > 0 || (isfinite(t->upper) && t->upper > 0));
    if (!valid) return invalid("fit_aft: invalid censored time");
    informative = informative || isfinite(t->upper);
  }
  if (!informative) return invalid("fit_aft: every observation is right-censored");
  const size_t q = p + 1;
  double* x = dalloc(n * q);
  double* ones = dalloc(n);
  double* theta = dalloc(q + 1);
  double* null_theta = dalloc(2);
  double* L = dalloc((q + 1) * (q + 1));
  double* information = dalloc((q + 1) * (q + 1));
  double* unit = dalloc(q + 1);
  double* column = dalloc(q + 1);
  Evaluation e = {0, dalloc(q + 1), dalloc((q + 1) * (q + 1))};
  Evaluation ne = {0, dalloc(2), dalloc(4)};
  datamunge_status st = DATAMUNGE_OK;
  if (!x || !ones || !theta || !null_theta || !L || !information || !unit || !column || !e.grad || !e.hess || !ne.grad ||
      !ne.hess) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    x[i * q] = 1;
    for (size_t a = 0; a < p; ++a) {
      if (!isfinite(AT(covariates, i, a))) {
        st = invalid("fit_aft: covariates must be finite");
        goto done;
      }
      x[i * q + a + 1] = AT(covariates, i, a);
    }
  }
  out->distribution = options->distribution;
  const int fixed = options->distribution == DATAMUNGE_STATS_AFT_EXPONENTIAL;
  size_t m = 0;
  if ((st = maximize(options->distribution, times, n, datamunge_cmat_f64_of(x, n, q), options, theta, &m, &e,
                     &out->iterations, &out->converged)) != DATAMUNGE_OK)
    goto done;
  for (size_t a = 0; a < m * m; ++a) information[a] = -e.hess[a];
  int ok = 0;
  if ((st = cholesky(information, m, L, &ok)) != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_aft: information matrix is singular");
    goto done;
  }
  out->covariance = dalloc(m * m);
  out->coefficients = dalloc(q);
  out->standard_errors = dalloc(q);
  out->time_ratios = dalloc(p);
  out->time_ratio_lower = dalloc(p);
  out->time_ratio_upper = dalloc(p);
  if (!out->covariance || !out->coefficients || !out->standard_errors || !out->time_ratios || !out->time_ratio_lower ||
      !out->time_ratio_upper) {
    st = no_memory();
    goto done;
  }
  out->covariance_size = m;
  for (size_t j = 0; j < m; ++j) {
    for (size_t i = 0; i < m; ++i) unit[i] = 0.0;
    unit[j] = 1;
    if ((st = solve(L, m, ok, unit, column)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < m; ++i) out->covariance[i * m + j] = column[i];
  }
  out->coefficient_count = q;
  memcpy(out->coefficients, theta, q * sizeof *theta);
  for (size_t a = 0; a <= p; ++a) out->standard_errors[a] = sqrt(out->covariance[a * m + a]);
  if (!fixed) {
    out->scale = exp(theta[p + 1]);
    out->log_scale_standard_error = sqrt(out->covariance[(p + 1) * m + p + 1]);
  }
  out->log_likelihood = e.value;
  double z = 0;
  if ((st = datamunge_random_normal_quantile(.5 + options->confidence / 2, 0.0, 1.0, &z)) != DATAMUNGE_OK) goto done;
  for (size_t a = 1; a <= p; ++a) {
    out->time_ratios[a - 1] = exp(out->coefficients[a]);
    out->time_ratio_lower[a - 1] = exp(out->coefficients[a] - z * out->standard_errors[a]);
    out->time_ratio_upper[a - 1] = exp(out->coefficients[a] + z * out->standard_errors[a]);
  }
  out->degrees_of_freedom = p;
  if (p == 0) {
    out->null_log_likelihood = out->log_likelihood;
  } else {
    size_t iterations = 0, nm = 0;
    int converged = 0;
    for (size_t i = 0; i < n; ++i) ones[i] = 1.0;
    if ((st = maximize(options->distribution, times, n, datamunge_cmat_f64_of(ones, n, 1), options, null_theta, &nm, &ne,
                       &iterations, &converged)) != DATAMUNGE_OK)
      goto done;
    out->null_log_likelihood = ne.value;
    const double chi = 2 * (out->log_likelihood - out->null_log_likelihood);
    out->chi_square = 0.0 < chi ? chi : 0.0;
    out->p_value = datamunge_stats_detail_chi_squared_test_survival(out->chi_square, (double)p);
  }
done:
  datamunge_free(x);
  datamunge_free(ones);
  datamunge_free(theta);
  datamunge_free(null_theta);
  datamunge_free(L);
  datamunge_free(information);
  datamunge_free(unit);
  datamunge_free(column);
  datamunge_free(e.grad);
  datamunge_free(e.hess);
  datamunge_free(ne.grad);
  datamunge_free(ne.hess);
  if (st != DATAMUNGE_OK) datamunge_stats_AftFit_clear(out);
  return st;
}
