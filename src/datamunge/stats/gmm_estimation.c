/** @file gmm_estimation.c
 *  @brief Generalized method of moments with Gauss-Newton minimisation and Hansen's J test. */
#include <datamunge/stats/gmm_estimation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define FN "generalized_method_of_moments: "

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, FN "out of memory");
}

/* Statuses whose C++ exceptions derive from std::runtime_error. */
static int runtime_class(datamunge_status st) {
  return st == DATAMUNGE_RUNTIME_ERROR || st == DATAMUNGE_OVERFLOW || st == DATAMUNGE_IO_ERROR ||
         st == DATAMUNGE_UNSUPPORTED || st == DATAMUNGE_UNDERFLOW_ERROR;
}

static double max_d(double a, double b) { return a < b ? b : a; }

/* Scratch shared by the steps. */
typedef struct {
  const datamunge_stats_GmmMoments* m;
  size_t k, q, n;
  double *G, *h, *L, *grad, *step, *trial, *gbar, *trial_gbar, *up, *down, *mu, *md;
  double *Lq, *e, *col;
} Ctx;

/* Moments at theta; shape checks use q and n when nonzero. */
static datamunge_status evaluate(const Ctx* c, const double* theta, size_t q, size_t n, datamunge_cmat_f64* g) {
  memset(g, 0, sizeof *g);
  DATAMUNGE_TRY(c->m->moments(c->m->user, theta, c->k, g));
  if ((q != 0 && g->cols != q) || (n != 0 && g->rows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "the moment matrix changed shape");
  for (size_t i = 0; i < g->rows; ++i)
    for (size_t j = 0; j < g->cols; ++j)
      if (!isfinite(AT(*g, i, j))) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, FN "nonfinite moments");
  return DATAMUNGE_OK;
}

static void column_means(datamunge_cmat_f64 g, double* m) {
  for (size_t j = 0; j < g.cols; ++j) m[j] = 0.0;
  for (size_t i = 0; i < g.rows; ++i)
    for (size_t j = 0; j < g.cols; ++j) m[j] += AT(g, i, j);
  for (size_t j = 0; j < g.cols; ++j) m[j] /= (double)g.rows;
}

static datamunge_status evaluate_means(const Ctx* c, const double* theta, double* m) {
  datamunge_cmat_f64 g;
  DATAMUNGE_TRY(evaluate(c, theta, c->q, c->n, &g));
  column_means(g, m);
  return DATAMUNGE_OK;
}

/* q x q covariance of the moment rows (divisor n), into s; mean is q scratch. */
static void moment_covariance(datamunge_cmat_f64 g, int centered, double* mean, double* s) {
  const size_t n = g.rows, q = g.cols;
  if (centered)
    column_means(g, mean);
  else
    for (size_t a = 0; a < q; ++a) mean[a] = 0.0;
  for (size_t a = 0; a < q * q; ++a) s[a] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < q; ++a)
      for (size_t b = 0; b <= a; ++b) s[a * q + b] += (AT(g, i, a) - mean[a]) * (AT(g, i, b) - mean[b]);
  for (size_t a = 0; a < q; ++a)
    for (size_t b = 0; b <= a; ++b) s[b * q + a] = s[a * q + b] = s[a * q + b] / (double)n;
}

/* Inverse of an SPD m x m matrix (L, e and col are scratch of m*m, m, m). */
static datamunge_status spd_inverse(const double* a, size_t m, const char* what, double* L, double* e, double* col,
                                    double* inv) {
  for (size_t i = 0; i < m * m; ++i) L[i] = 0.0;
  int ok = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, m, m), datamunge_mat_f64_of(L, m, m), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, FN "singular %s", what);
  for (size_t c = 0; c < m; ++c) {
    for (size_t r = 0; r < m; ++r) e[r] = 0.0;
    e[c] = 1;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), ok,
                                                                   datamunge_cvec_f64_of(e, m), datamunge_vec_f64_of(col, m)));
    for (size_t r = 0; r < m; ++r) inv[r * m + c] = col[r];
  }
  return DATAMUNGE_OK;
}

static double quadratic(const double* v, size_t m, const double* w) {
  double s = 0;
  for (size_t a = 0; a < m; ++a)
    for (size_t b = 0; b < m; ++b) s += v[a] * w[a * m + b] * v[b];
  return s;
}

/* q x k Jacobian of the mean moments into c->G. */
static datamunge_status mean_jacobian(Ctx* c, const double* theta) {
  const size_t k = c->k, q = c->q;
  if (c->m->jacobian) {
    datamunge_cmat_f64 g;
    memset(&g, 0, sizeof g);
    DATAMUNGE_TRY(c->m->jacobian(c->m->user, theta, k, &g));
    if (g.rows != q || g.cols != k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "the Jacobian must be q-by-k");
    for (size_t a = 0; a < q; ++a)
      for (size_t j = 0; j < k; ++j) c->G[a * k + j] = AT(g, a, j);
    return DATAMUNGE_OK;
  }
  for (size_t a = 0; a < q * k; ++a) c->G[a] = 0.0;
  for (size_t j = 0; j < k; ++j) {
    const double h = 1e-6 * max_d(1.0, fabs(theta[j]));
    memcpy(c->up, theta, k * sizeof *theta);
    memcpy(c->down, theta, k * sizeof *theta);
    c->up[j] += h;
    c->down[j] -= h;
    DATAMUNGE_TRY(evaluate_means(c, c->up, c->mu));
    DATAMUNGE_TRY(evaluate_means(c, c->down, c->md));
    for (size_t a = 0; a < q; ++a) c->G[a * k + j] = (c->mu[a] - c->md[a]) / (c->up[j] - c->down[j]);
  }
  return DATAMUNGE_OK;
}

/* out (k x k) = g' w g for g (q x k) and w (q x q). */
static void gwg(const double* g, size_t q, size_t k, const double* w, double* out) {
  for (size_t a = 0; a < k * k; ++a) out[a] = 0.0;
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b)
      for (size_t r = 0; r < q; ++r)
        for (size_t s = 0; s < q; ++s) out[a * k + b] += g[r * k + a] * w[r * q + s] * g[s * k + b];
}

/* Gauss-Newton minimisation of gbar' W gbar from theta (updated); *done is 1 when it settled. */
static datamunge_status minimise(Ctx* c, const double* w, double* theta, int* done) {
  const size_t k = c->k, q = c->q;
  *done = 0;
  DATAMUNGE_TRY(evaluate_means(c, theta, c->gbar));
  double value = quadratic(c->gbar, q, w);
  for (int iter = 0; iter < 500; ++iter) {
    DATAMUNGE_TRY(mean_jacobian(c, theta));
    gwg(c->G, q, k, w, c->h);
    for (size_t a = 0; a < k; ++a) {
      c->grad[a] = 0.0;
      for (size_t r = 0; r < q; ++r)
        for (size_t s = 0; s < q; ++s) c->grad[a] += c->G[r * k + a] * w[r * q + s] * c->gbar[s];
    }
    for (size_t a = 0; a < k * k; ++a) c->L[a] = 0.0;
    int ok = 0;
    DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(c->h, k, k), datamunge_mat_f64_of(c->L, k, k), &ok));
    if (!ok)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, FN "the moments do not identify theta (singular G'WG)");
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(c->L, k, k), ok,
                                                                   datamunge_cvec_f64_of(c->grad, k),
                                                                   datamunge_vec_f64_of(c->step, k)));
    double t = 1;
    int improved = 0;
    double trial_value = value;
    for (int half = 0; half < 60; ++half, t /= 2) {
      for (size_t a = 0; a < k; ++a) c->trial[a] = theta[a] - t * c->step[a];
      const datamunge_status st = evaluate_means(c, c->trial, c->mu);
      if (runtime_class(st)) continue; /* outside the moment function's domain: shorten the step */
      if (st != DATAMUNGE_OK) return st;
      memcpy(c->trial_gbar, c->mu, q * sizeof *c->mu);
      trial_value = quadratic(c->trial_gbar, q, w);
      if (trial_value <= value) {
        improved = 1;
        break;
      }
    }
    if (!improved) {
      *done = 1; /* no decrease possible along the Gauss-Newton direction: at the minimum */
      return DATAMUNGE_OK;
    }
    double change = 0, scale = 0;
    for (size_t a = 0; a < k; ++a) {
      change = max_d(change, fabs(c->trial[a] - theta[a]));
      scale = max_d(scale, fabs(c->trial[a]));
    }
    const double drop = value - trial_value;
    memcpy(theta, c->trial, k * sizeof *theta);
    memcpy(c->gbar, c->trial_gbar, q * sizeof *c->gbar);
    value = trial_value;
    if (change <= 1e-13 * (1 + scale) || drop <= 1e-16 * (1 + value)) {
      *done = 1;
      return DATAMUNGE_OK;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_GmmResult_clear(datamunge_stats_GmmResult* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->standard_errors);
  datamunge_free(r->z_values);
  datamunge_free(r->p_values);
  datamunge_free(r->lower);
  datamunge_free(r->upper);
  datamunge_free(r->covariance);
  datamunge_free(r->weights);
  datamunge_free(r->mean_moments);
  memset(r, 0, sizeof *r);
}

static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }

datamunge_status datamunge_stats_generalized_method_of_moments(const datamunge_stats_GmmMoments* moments,
                                                               const double* start, size_t k,
                                                               const datamunge_stats_GmmOptions* options,
                                                               datamunge_stats_GmmResult* out) {
  memset(out, 0, sizeof *out);
  int finite = 1;
  for (size_t a = 0; a < k; ++a)
    if (!isfinite(start[a])) finite = 0;
  if (k == 0 || !finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "need a finite start");
  if (!(options->confidence > 0 && options->confidence < 1) || !(options->tolerance > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "bad confidence or tolerance");
  if (!moments || !moments->moments) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "no moment function");
  Ctx c;
  memset(&c, 0, sizeof c);
  c.m = moments;
  c.k = k;
  datamunge_cmat_f64 g0;
  DATAMUNGE_TRY(evaluate(&c, start, 0, 0, &g0));
  const size_t n = g0.rows, q = g0.cols;
  if (q < k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "fewer moments than parameters");
  if (n <= q) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "need more observations than moments");
  c.q = q;
  c.n = n;
  const size_t big = q * q > k * k ? q * q : k * k;
  c.G = dalloc(q * k);
  c.h = dalloc(k * k);
  c.L = dalloc(k * k);
  c.grad = dalloc(k);
  c.step = dalloc(k);
  c.trial = dalloc(k);
  c.gbar = dalloc(q);
  c.trial_gbar = dalloc(q);
  c.up = dalloc(k);
  c.down = dalloc(k);
  c.mu = dalloc(q);
  c.md = dalloc(q);
  c.Lq = dalloc(big);
  c.e = dalloc(q);
  c.col = dalloc(q);
  double* w = dalloc(q * q);
  double* s = dalloc(q * q);
  double* sinv = dalloc(q * q);
  double* info = dalloc(k * k);
  double* bread = dalloc(k * k);
  double* wg = dalloc(q * k);
  double* meat = dalloc(k * k);
  double* tmp = dalloc(k * k);
  double* previous = dalloc(k);
  double* theta = dalloc(k);
  datamunge_status st = DATAMUNGE_OK;
  if (!c.G || !c.h || !c.L || !c.grad || !c.step || !c.trial || !c.gbar || !c.trial_gbar || !c.up || !c.down ||
      !c.mu || !c.md || !c.Lq || !c.e || !c.col || !w || !s || !sinv || !info || !bread || !wg || !meat || !tmp ||
      !previous || !theta) {
    st = no_memory();
    goto done;
  }
  if (options->initial_weights.rows == 0 && options->initial_weights.cols == 0) {
    for (size_t a = 0; a < q; ++a) w[a * q + a] = 1;
  } else {
    if (options->initial_weights.rows != q || options->initial_weights.cols != q) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "initial weights must be q-by-q");
      goto done;
    }
    for (size_t a = 0; a < q; ++a)
      for (size_t b = 0; b < q; ++b) w[a * q + b] = AT(options->initial_weights, a, b);
    int ok = 0;
    for (size_t a = 0; a < q * q; ++a) c.Lq[a] = 0.0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(w, q, q), datamunge_mat_f64_of(c.Lq, q, q), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, FN "initial weights must be positive definite");
      goto done;
    }
  }
  out->k = k;
  out->q = q;
  out->n = n;
  out->df = q - k;
  memcpy(theta, start, k * sizeof *theta);
  int converged = 0;
  if ((st = minimise(&c, w, theta, &converged)) != DATAMUNGE_OK) goto done;
  out->steps = 1;
  const int reweight = q > k && options->estimator != DATAMUNGE_STATS_GMM_ONE_STEP;
  datamunge_cmat_f64 g;
  if (reweight) {
    const size_t rounds = options->estimator == DATAMUNGE_STATS_GMM_TWO_STEP ? 1 : options->max_iterations;
    int settled = options->estimator == DATAMUNGE_STATS_GMM_TWO_STEP;
    for (size_t r = 0; r < rounds; ++r) {
      if ((st = evaluate(&c, theta, q, n, &g)) != DATAMUNGE_OK) goto done;
      moment_covariance(g, options->centered, c.mu, s);
      if ((st = spd_inverse(s, q, "moment covariance", c.Lq, c.e, c.col, w)) != DATAMUNGE_OK) goto done;
      memcpy(previous, theta, k * sizeof *theta);
      int step_done = 0;
      if ((st = minimise(&c, w, theta, &step_done)) != DATAMUNGE_OK) goto done;
      converged = step_done && converged;
      ++out->steps;
      double change = 0, scale = 0;
      for (size_t a = 0; a < k; ++a) {
        change = max_d(change, fabs(theta[a] - previous[a]));
        scale = max_d(scale, fabs(previous[a]));
      }
      if (options->estimator == DATAMUNGE_STATS_GMM_ITERATED && change <= options->tolerance * (1 + scale)) {
        settled = 1;
        break;
      }
    }
    converged = converged && settled;
  }
  out->converged = converged;
  out->coefficients = dalloc(k);
  out->standard_errors = dalloc(k);
  out->z_values = dalloc(k);
  out->p_values = dalloc(k);
  out->lower = dalloc(k);
  out->upper = dalloc(k);
  out->covariance = dalloc(k * k);
  out->weights = dalloc(q * q);
  out->mean_moments = dalloc(q);
  if (!out->coefficients || !out->standard_errors || !out->z_values || !out->p_values || !out->lower || !out->upper ||
      !out->covariance || !out->weights || !out->mean_moments) {
    st = no_memory();
    goto done;
  }
  memcpy(out->coefficients, theta, k * sizeof *theta);
  memcpy(out->weights, w, q * q * sizeof *w);
  if ((st = evaluate(&c, theta, q, n, &g)) != DATAMUNGE_OK) goto done;
  column_means(g, out->mean_moments);
  out->objective = quadratic(out->mean_moments, q, w);
  moment_covariance(g, options->centered, c.mu, s);
  if ((st = mean_jacobian(&c, theta)) != DATAMUNGE_OK) goto done;
  const double dn = (double)n;
  if (reweight || q == k) {
    /* Efficient form; equals G^{-1} S G^{-T} when exactly identified. */
    if ((st = spd_inverse(s, q, "moment covariance", c.Lq, c.e, c.col, sinv)) != DATAMUNGE_OK) goto done;
    gwg(c.G, q, k, sinv, info);
    if ((st = spd_inverse(info, k, "information matrix", c.Lq, c.e, c.col, out->covariance)) != DATAMUNGE_OK) goto done;
  } else {
    /* Sandwich (G'WG)^{-1} G'W S W G (G'WG)^{-1}. */
    gwg(c.G, q, k, w, info);
    if ((st = spd_inverse(info, k, "G'WG", c.Lq, c.e, c.col, bread)) != DATAMUNGE_OK) goto done;
    for (size_t r = 0; r < q; ++r)
      for (size_t a = 0; a < k; ++a)
        for (size_t cc = 0; cc < q; ++cc) wg[r * k + a] += w[r * q + cc] * c.G[cc * k + a];
    gwg(wg, q, k, s, meat);
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b)
        for (size_t cc = 0; cc < k; ++cc) tmp[a * k + b] += bread[a * k + cc] * meat[cc * k + b];
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b)
        for (size_t cc = 0; cc < k; ++cc) out->covariance[a * k + b] += tmp[a * k + cc] * bread[cc * k + b];
  }
  for (size_t a = 0; a < k * k; ++a) out->covariance[a] /= dn;
  if (q > k) {
    if (reweight) {
      out->j_statistic = dn * out->objective;
    } else {
      if ((st = spd_inverse(s, q, "moment covariance", c.Lq, c.e, c.col, sinv)) != DATAMUNGE_OK) goto done;
      out->j_statistic = dn * quadratic(out->mean_moments, q, sinv);
    }
    double cdf = 0;
    if ((st = datamunge_random_chi_squared_cdf(out->j_statistic, (double)(q - k), &cdf)) != DATAMUNGE_OK) goto done;
    out->j_p_value = 1 - cdf;
  } else {
    out->j_statistic = 0;
    out->j_p_value = 1;
  }
  double z = 0;
  if ((st = datamunge_random_normal_quantile(0.5 + options->confidence / 2, 0.0, 1.0, &z)) != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < k; ++a) {
    const double se = sqrt(out->covariance[a * k + a]);
    out->standard_errors[a] = se;
    out->z_values[a] = theta[a] / se;
    double p = 0;
    if ((st = datamunge_random_normal_cdf(-fabs(theta[a] / se), 0.0, 1.0, &p)) != DATAMUNGE_OK) goto done;
    out->p_values[a] = 2 * p;
    out->lower[a] = theta[a] - z * se;
    out->upper[a] = theta[a] + z * se;
  }
done:
  datamunge_free(c.G);
  datamunge_free(c.h);
  datamunge_free(c.L);
  datamunge_free(c.grad);
  datamunge_free(c.step);
  datamunge_free(c.trial);
  datamunge_free(c.gbar);
  datamunge_free(c.trial_gbar);
  datamunge_free(c.up);
  datamunge_free(c.down);
  datamunge_free(c.mu);
  datamunge_free(c.md);
  datamunge_free(c.Lq);
  datamunge_free(c.e);
  datamunge_free(c.col);
  datamunge_free(w);
  datamunge_free(s);
  datamunge_free(sinv);
  datamunge_free(info);
  datamunge_free(bread);
  datamunge_free(wg);
  datamunge_free(meat);
  datamunge_free(tmp);
  datamunge_free(previous);
  datamunge_free(theta);
  if (st != DATAMUNGE_OK) datamunge_stats_GmmResult_clear(out);
  return st;
}
