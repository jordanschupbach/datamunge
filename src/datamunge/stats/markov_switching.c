/** @file markov_switching.c
 *  @brief Hamilton filter, Kim smoother, EM start, L-BFGS refinement and Hessian standard
 *         errors (see markov_switching.h).
 */
#include <datamunge/stats/markov_switching.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/lbfgs.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double* zeros(size_t count) {
  double* p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

/** @brief Inverse of the n x n row-major @p a by LU (as linalg::lu(a).inverse()). */
static datamunge_status lu_inverse(const double* a, size_t n, double* out) {
  double* lu = zeros(n * n);
  size_t* piv = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!lu || !piv) {
    st = no_memory();
  } else {
    memcpy(lu, a, n * n * sizeof(double));
    for (size_t i = 0; i < n * n; ++i) out[i] = 0.0;
    int singular = 0;
    st = datamunge_linalg_lu_f64(datamunge_mat_f64_of(lu, n, n), piv, &singular);
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_LUDecomposition_inverse_f64(datamunge_cmat_f64_of(lu, n, n), piv, singular,
                                                        datamunge_mat_f64_of(out, n, n));
  }
  datamunge_free(lu);
  datamunge_free(piv);
  return st;
}

/** @brief Solution of a x = b by LU (as linalg::lu(a).solve(b)). */
static datamunge_status lu_solve(const double* a, size_t n, const double* b, double* x) {
  double* lu = zeros(n * n);
  size_t* piv = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!lu || !piv) {
    st = no_memory();
  } else {
    memcpy(lu, a, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) x[i] = 0.0;
    int singular = 0;
    st = datamunge_linalg_lu_f64(datamunge_mat_f64_of(lu, n, n), piv, &singular);
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_LUDecomposition_solve_f64(datamunge_cmat_f64_of(lu, n, n), piv, singular,
                                                      datamunge_cvec_f64_of(b, n), datamunge_vec_f64_of(x, n));
  }
  datamunge_free(lu);
  datamunge_free(piv);
  return st;
}

/** @brief Parameters in natural form. */
typedef struct Params {
  double* p;    /* k x k transition, rows = source */
  double* beta; /* k x p coefficients */
  double* var;  /* k variances */
} Params;

/** @brief Data and scratch shared by every likelihood evaluation. */
typedef struct Model {
  const double* y;
  const double* x; /* n x p design */
  size_t n, k, p, d;
  int shared;
  double *a, *ata, *rhs, *inv; /* steady-state scratch */
  double *prob, *pred, *joint;
  Params scratch; /* natural parameters for objective evaluations */
  double *z, *grad;
} Model;

static int params_alloc(Params* q, size_t k, size_t p) {
  q->p = zeros(k * k);
  q->beta = zeros(k * p);
  q->var = zeros(k);
  return q->p && q->beta && q->var;
}

static void params_free(Params* q) {
  datamunge_free(q->p);
  datamunge_free(q->beta);
  datamunge_free(q->var);
  q->p = q->beta = q->var = NULL;
}

/** @brief Ergodic distribution: least-squares solution of pi'(I - P) = 0, sum pi = 1, bounded
 *         below by 1e-20. */
static datamunge_status steady_state(Model* m, const double* P, double* pi) {
  const size_t k = m->k;
  double* a = m->a;
  double* ata = m->ata;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) a[i * k + j] = (i == j ? 1.0 : 0.0) - P[j * k + i];
  for (size_t j = 0; j < k; ++j) a[k * k + j] = 1;
  for (size_t i = 0; i < k * k; ++i) ata[i] = 0.0;
  for (size_t i = 0; i < k; ++i) {
    m->rhs[i] = a[k * k + i];
    for (size_t j = 0; j < k; ++j)
      for (size_t r = 0; r <= k; ++r) ata[i * k + j] += a[r * k + i] * a[r * k + j];
  }
  datamunge_status st = lu_inverse(ata, k, m->inv);
  if (st != DATAMUNGE_OK) return st;
  for (size_t i = 0; i < k; ++i) {
    pi[i] = 0.0;
    for (size_t j = 0; j < k; ++j) pi[i] += m->inv[i * k + j] * m->rhs[j];
  }
  for (size_t i = 0; i < k; ++i) pi[i] = pi[i] < 1e-20 ? 1e-20 : pi[i];
  return DATAMUNGE_OK;
}

/** @brief Hamilton filter; stores predicted/filtered probabilities (n x k) when non-NULL. */
static datamunge_status hamilton(Model* m, const Params* q, double* loglik, double* predicted, double* filtered) {
  const size_t n = m->n, k = m->k, p = m->p;
  double* prob = m->prob;
  double* pred = m->pred;
  double* joint = m->joint;
  *loglik = 0;
  datamunge_status st = steady_state(m, q->p, prob);
  if (st != DATAMUNGE_OK) return st;
  for (size_t t = 0; t < n; ++t) {
    for (size_t j = 0; j < k; ++j) {
      pred[j] = 0;
      for (size_t i = 0; i < k; ++i) pred[j] += q->p[i * k + j] * prob[i];
    }
    double total = 0;
    for (size_t j = 0; j < k; ++j) {
      double mean = 0;
      for (size_t c = 0; c < p; ++c) mean += m->x[t * p + c] * q->beta[j * p + c];
      const double r = m->y[t] - mean;
      const double density = exp(-.5 * r * r / q->var[j]) / sqrt(2 * 3.141592653589793 * q->var[j]);
      joint[j] = pred[j] * density;
      total += joint[j];
    }
    *loglik += log(total);
    for (size_t j = 0; j < k; ++j) prob[j] = joint[j] / total;
    if (predicted) {
      memcpy(predicted + t * k, pred, k * sizeof(double));
      memcpy(filtered + t * k, prob, k * sizeof(double));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Kim smoother into @p s (n x k). */
static void kim(const double* predicted, const double* filtered, const double* P, size_t n, size_t k, double* s) {
  memcpy(s + (n - 1) * k, filtered + (n - 1) * k, k * sizeof(double));
  for (size_t t = n - 1; t-- > 0;)
    for (size_t i = 0; i < k; ++i) {
      double sum = 0;
      for (size_t j = 0; j < k; ++j) {
        const double pr = predicted[(t + 1) * k + j];
        sum += P[i * k + j] * s[(t + 1) * k + j] / (pr < 1e-300 ? 1e-300 : pr);
      }
      s[t * k + i] = filtered[t * k + i] * sum;
    }
}

/** @brief Packs natural parameters in statsmodels order into @p v. */
static void pack(const Params* q, size_t k, size_t p, int shared, double* v) {
  size_t idx = 0;
  for (size_t j = 0; j + 1 < k; ++j)
    for (size_t i = 0; i < k; ++i) v[idx++] = q->p[i * k + j];
  for (size_t c = 0; c < p; ++c)
    for (size_t s = 0; s < k; ++s) v[idx++] = q->beta[s * p + c];
  if (shared)
    v[idx++] = q->var[0];
  else
    for (size_t s = 0; s < k; ++s) v[idx++] = q->var[s];
}

/** @brief Unpacks statsmodels-ordered natural parameters into @p q. */
static void unpack(const double* v, size_t k, size_t p, int shared, Params* q) {
  size_t idx = 0;
  for (size_t i = 0; i < k * k; ++i) q->p[i] = 0.0;
  for (size_t j = 0; j + 1 < k; ++j)
    for (size_t i = 0; i < k; ++i) q->p[i * k + j] = v[idx++];
  for (size_t i = 0; i < k; ++i) {
    double sum = 0;
    for (size_t j = 0; j + 1 < k; ++j) sum += q->p[i * k + j];
    q->p[i * k + k - 1] = 1 - sum;
  }
  for (size_t c = 0; c < p; ++c)
    for (size_t s = 0; s < k; ++s) q->beta[s * p + c] = v[idx++];
  for (size_t s = 0; s < k; ++s) q->var[s] = shared ? v[idx] : v[idx + s];
}

/** @brief Natural parameters from unconstrained coordinates (softmax rows, log variances). */
static void natural(const Model* m, const double* u, Params* q) {
  const size_t k = m->k, p = m->p;
  size_t idx = 0;
  for (size_t i = 0; i < k; ++i) {
    double top = 0;
    for (size_t j = 0; j + 1 < k; ++j) top = top < u[idx + j] ? u[idx + j] : top;
    double sum = exp(-top);
    for (size_t j = 0; j + 1 < k; ++j) sum += exp(u[idx + j] - top);
    for (size_t j = 0; j + 1 < k; ++j) q->p[i * k + j] = exp(u[idx + j] - top) / sum;
    q->p[i * k + k - 1] = exp(-top) / sum;
    idx += k - 1;
  }
  for (size_t s = 0; s < k; ++s)
    for (size_t c = 0; c < p; ++c) q->beta[s * p + c] = u[idx++];
  for (size_t s = 0; s < k; ++s) q->var[s] = exp(m->shared ? u[idx] : u[idx + s]);
}

/** @brief Unconstrained coordinates from natural parameters. */
static void coordinates(const Model* m, const Params* q, double* u) {
  const size_t k = m->k, p = m->p;
  size_t idx = 0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j + 1 < k; ++j) {
      const double a = q->p[i * k + j], b = q->p[i * k + k - 1];
      u[idx++] = log(a < 1e-12 ? 1e-12 : a) - log(b < 1e-12 ? 1e-12 : b);
    }
  for (size_t s = 0; s < k; ++s)
    for (size_t c = 0; c < p; ++c) u[idx++] = q->beta[s * p + c];
  if (m->shared)
    u[idx++] = log(q->var[0]);
  else
    for (size_t s = 0; s < k; ++s) u[idx++] = log(q->var[s]);
}

/** @brief Negative log likelihood in unconstrained coordinates (1e300 when not finite). */
static datamunge_status objective(Model* m, const double* u, double* value) {
  natural(m, u, &m->scratch);
  double ll = 0;
  datamunge_status st = hamilton(m, &m->scratch, &ll, NULL, NULL);
  if (st != DATAMUNGE_OK) return st;
  const double v = -ll;
  *value = isfinite(v) ? v : 1e300;
  return DATAMUNGE_OK;
}

/** @brief Central-difference gradient into @p g (uses m->z). */
static datamunge_status gradient(Model* m, const double* u, double* g) {
  const size_t d = m->d;
  double* z = m->z;
  memcpy(z, u, d * sizeof(double));
  for (size_t i = 0; i < d; ++i) {
    const double au = fabs(u[i]);
    const double h = 1e-6 * (1.0 < au ? au : 1.0);
    double up = 0, down = 0;
    datamunge_status st;
    z[i] = u[i] + h;
    if ((st = objective(m, z, &up)) != DATAMUNGE_OK) return st;
    z[i] = u[i] - h;
    if ((st = objective(m, z, &down)) != DATAMUNGE_OK) return st;
    z[i] = u[i];
    g[i] = (up - down) / (2 * h);
  }
  return DATAMUNGE_OK;
}

static datamunge_status evaluate_cb(void* self, const double* x, size_t n, double* value) {
  (void)n;
  return objective((Model*)self, x, value);
}

static datamunge_status gradient_cb(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Model* m = (Model*)self;
  datamunge_status st = gradient(m, x, m->grad);
  *out = m->grad;
  *size = n;
  return st;
}

/** @brief One EM step from smoothed probabilities: @p next from @p q; *ll = log likelihood at q. */
static datamunge_status em_step(Model* m, const Params* q, Params* next, double* ll, double* predicted,
                                double* filtered, double* s, double* counts, double* xtx, double* xty,
                                double* inv) {
  const size_t n = m->n, k = m->k, p = m->p;
  datamunge_status st = hamilton(m, q, ll, predicted, filtered);
  if (st != DATAMUNGE_OK) return st;
  kim(predicted, filtered, q->p, n, k, s);
  memcpy(next->p, q->p, k * k * sizeof(double));
  memcpy(next->beta, q->beta, k * p * sizeof(double));
  memcpy(next->var, q->var, k * sizeof(double));
  for (size_t i = 0; i < k * k; ++i) counts[i] = 0.0;
  for (size_t t = 1; t < n; ++t)
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) {
        const double pr = predicted[t * k + j];
        counts[i * k + j] += filtered[(t - 1) * k + i] * q->p[i * k + j] * s[t * k + j] / (pr < 1e-300 ? 1e-300 : pr);
      }
  for (size_t i = 0; i < k; ++i) {
    double row = 0;
    for (size_t j = 0; j < k; ++j) row += counts[i * k + j];
    for (size_t j = 0; j < k; ++j) next->p[i * k + j] = row > 0 ? counts[i * k + j] / row : 1.0 / (double)k;
  }
  double pooled = 0;
  for (size_t r = 0; r < k; ++r) {
    for (size_t i = 0; i < p * p; ++i) xtx[i] = 0.0;
    for (size_t i = 0; i < p; ++i) xty[i] = 0.0;
    double weight = 0;
    for (size_t t = 0; t < n; ++t) {
      const double w = s[t * k + r];
      weight += w;
      for (size_t a = 0; a < p; ++a) {
        xty[a] += w * m->x[t * p + a] * m->y[t];
        for (size_t b = 0; b < p; ++b) xtx[a * p + b] += w * m->x[t * p + a] * m->x[t * p + b];
      }
    }
    if ((st = lu_inverse(xtx, p, inv)) != DATAMUNGE_OK) return st;
    for (size_t a = 0; a < p; ++a) {
      next->beta[r * p + a] = 0;
      for (size_t b = 0; b < p; ++b) next->beta[r * p + a] += inv[a * p + b] * xty[b];
    }
    double ss = 0;
    for (size_t t = 0; t < n; ++t) {
      double mean = 0;
      for (size_t a = 0; a < p; ++a) mean += m->x[t * p + a] * next->beta[r * p + a];
      ss += s[t * k + r] * (m->y[t] - mean) * (m->y[t] - mean);
    }
    pooled += ss;
    next->var[r] = ss / (weight < 1e-300 ? 1e-300 : weight);
  }
  if (m->shared)
    for (size_t r = 0; r < k; ++r) next->var[r] = pooled / (double)n;
  for (size_t r = 0; r < k; ++r) next->var[r] = next->var[r] < 1e-10 ? 1e-10 : next->var[r];
  return DATAMUNGE_OK;
}

void datamunge_stats_MarkovSwitchingFit_clear(datamunge_stats_MarkovSwitchingFit* fit) {
  if (!fit) return;
  datamunge_free(fit->transition);
  datamunge_free(fit->coefficients);
  datamunge_free(fit->variances);
  datamunge_free(fit->steady_state);
  datamunge_free(fit->expected_durations);
  datamunge_free(fit->parameters);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->filtered_probabilities);
  datamunge_free(fit->smoothed_probabilities);
  memset(fit, 0, sizeof *fit);
}

/** @brief Hessian log likelihood in natural parameters @p v (scratch params @p q). */
static datamunge_status natural_ll(Model* m, const double* v, Params* q, double* out) {
  unpack(v, m->k, m->p, m->shared, q);
  return hamilton(m, q, out, NULL, NULL);
}

datamunge_status datamunge_stats_fit_markov_switching(const double* y, size_t n, datamunge_cmat_f64 x,
                                                      const datamunge_stats_MarkovSwitchingOptions* options,
                                                      datamunge_stats_MarkovSwitchingFit* out) {
  memset(out, 0, sizeof *out);
  const size_t k = options->regimes;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_markov_switching: need at least two regimes");
  if (x.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_markov_switching: x must have one row per observation");
  const size_t p = x.cols + (options->intercept ? 1 : 0);
  if (p == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_markov_switching: need a constant or at least one regressor");
  const int shared = !options->switching_variance;
  const size_t q_count = k * (k - 1) + k * p + (shared ? 1 : k);
  const size_t need = 2 * q_count;
  if (n < (10 < need ? need : 10))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_markov_switching: too few observations for the parameters");
  datamunge_status st = DATAMUNGE_OK;
  const size_t d = q_count; /* unconstrained and natural parameter counts agree */
  Model m;
  memset(&m, 0, sizeof m);
  m.y = y;
  m.n = n;
  m.k = k;
  m.p = p;
  m.d = d;
  m.shared = shared;
  Params q = {NULL, NULL, NULL}, next = {NULL, NULL, NULL}, hq = {NULL, NULL, NULL};
  double* design = zeros(n * p);
  double* predicted = zeros(n * k);
  double* filtered = zeros(n * k);
  double* smooth = zeros(n * k);
  double* counts = zeros(k * k);
  double* xtx = zeros(p * p);
  double* xty = zeros(p);
  double* ols = zeros(p);
  double* inv = zeros(p * p);
  double* resid = zeros(n);
  double* u = zeros(d);
  double* g = zeros(d);
  double* gp = zeros(d);
  double* gm = zeros(d);
  double* z = zeros(d);
  double* h = zeros(d * d);
  double* delta = zeros(d);
  double* hstep = zeros(d);
  double* v = zeros(d);
  double* hess = zeros(d * d);
  double* cov = zeros(d * d);
  m.a = zeros((k + 1) * k);
  m.ata = zeros(k * k);
  m.rhs = zeros(k);
  m.inv = zeros(k * k);
  m.prob = zeros(k);
  m.pred = zeros(k);
  m.joint = zeros(k);
  m.z = zeros(d);
  m.grad = zeros(d);
  if (!design || !predicted || !filtered || !smooth || !counts || !xtx || !xty || !ols || !inv || !resid || !u ||
      !g || !gp || !gm || !z || !h || !delta || !hstep || !v || !hess || !cov || !m.a || !m.ata || !m.rhs ||
      !m.inv || !m.prob || !m.pred || !m.joint || !m.z || !m.grad || !params_alloc(&q, k, p) ||
      !params_alloc(&next, k, p) || !params_alloc(&hq, k, p) || !params_alloc(&m.scratch, k, p)) {
    st = no_memory();
    goto done;
  }
  for (size_t t = 0; t < n; ++t) {
    if (!isfinite(y[t])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_markov_switching: y must be finite");
      goto done;
    }
    size_t c = 0;
    if (options->intercept) design[t * p + c++] = 1;
    for (size_t j = 0; j < x.cols; ++j) {
      const double xv = x.data[(ptrdiff_t)t * x.row_stride + (ptrdiff_t)j * x.col_stride];
      if (!isfinite(xv)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_markov_switching: x must be finite");
        goto done;
      }
      design[t * p + c++] = xv;
    }
  }
  m.x = design;

  /* statsmodels' start: equal transitions, beta_s = OLS * s/k, variances linspace(v/10, v). */
  for (size_t t = 0; t < n; ++t)
    for (size_t a = 0; a < p; ++a) {
      xty[a] += design[t * p + a] * y[t];
      for (size_t b = 0; b < p; ++b) xtx[a * p + b] += design[t * p + a] * design[t * p + b];
    }
  if ((st = lu_inverse(xtx, p, inv)) != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) ols[a] += inv[a * p + b] * xty[b];
  {
    double rbar = 0, rss = 0;
    for (size_t t = 0; t < n; ++t) {
      double mean = 0;
      for (size_t a = 0; a < p; ++a) mean += design[t * p + a] * ols[a];
      resid[t] = y[t] - mean;
      rbar += resid[t];
    }
    rbar /= (double)n;
    for (size_t t = 0; t < n; ++t) rss += (resid[t] - rbar) * (resid[t] - rbar);
    const double variance = rss / (double)n;
    if (!(variance > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_markov_switching: the regression fits exactly");
      goto done;
    }
    for (size_t i = 0; i < k * k; ++i) q.p[i] = 1.0 / (double)k;
    for (size_t s = 0; s < k; ++s) {
      for (size_t a = 0; a < p; ++a) q.beta[s * p + a] = ols[a] * (double)s / (double)k;
      q.var[s] = shared ? variance
                        : variance / 10 + (variance - variance / 10) * (double)s / (double)(k - 1);
    }
  }

  {
    double previous = -INFINITY;
    for (size_t it = 0; it < options->em_iterations; ++it) {
      double ll = 0;
      if ((st = em_step(&m, &q, &next, &ll, predicted, filtered, smooth, counts, xtx, xty, inv)) != DATAMUNGE_OK)
        goto done;
      const Params t = q;
      q = next;
      next = t;
      const double al = fabs(ll);
      if (fabs(ll - previous) < 1e-10 * (1.0 < al ? al : 1.0)) break;
      previous = ll;
    }
  }

  coordinates(&m, &q, u);
  {
    datamunge_optim_LBFGSOptions controls = datamunge_optim_LBFGSOptions_default();
    controls.max_iterations = options->max_iterations;
    controls.tolerance = 1e-10;
    const datamunge_optim_DifferentiableFunction fn = {&m, evaluate_cb, gradient_cb};
    double value = 0;
    if ((st = datamunge_optim_LBFGS_optimize(&controls, &fn, u, d, &value)) != DATAMUNGE_OK) goto done;
  }
  /* Safeguarded Newton steps with a finite-difference Hessian of the gradient. */
  for (int it = 0; it < 5; ++it) {
    if ((st = gradient(&m, u, g)) != DATAMUNGE_OK) goto done;
    memcpy(z, u, d * sizeof(double));
    for (size_t j = 0; j < d; ++j) {
      const double au = fabs(u[j]);
      const double step = 1e-4 * (1.0 < au ? au : 1.0);
      z[j] = u[j] + step;
      if ((st = gradient(&m, z, gp)) != DATAMUNGE_OK) goto done;
      z[j] = u[j] - step;
      if ((st = gradient(&m, z, gm)) != DATAMUNGE_OK) goto done;
      z[j] = u[j];
      for (size_t i = 0; i < d; ++i) h[i * d + j] = (gp[i] - gm[i]) / (2 * step);
    }
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < i; ++j) h[i * d + j] = h[j * d + i] = .5 * (h[i * d + j] + h[j * d + i]);
    if (lu_solve(h, d, g, delta) != DATAMUNGE_OK) break; /* the C++ catches std::exception */
    double f0 = 0;
    if ((st = objective(&m, u, &f0)) != DATAMUNGE_OK) goto done;
    int improved = 0;
    for (double scale = 1; scale > 1e-4; scale /= 2) {
      for (size_t i = 0; i < d; ++i) z[i] = u[i] - scale * delta[i];
      double fz = 0;
      if ((st = objective(&m, z, &fz)) != DATAMUNGE_OK) goto done;
      if (fz <= f0) {
        memcpy(u, z, d * sizeof(double));
        improved = 1;
        break;
      }
    }
    if (!improved) break;
  }
  natural(&m, u, &q);
  double largest = 0;
  if ((st = gradient(&m, u, g)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < d; ++i) largest = largest < fabs(g[i]) ? fabs(g[i]) : largest;

  out->n = n;
  out->regimes = k;
  out->regressors = p;
  out->parameter_count = d;
  out->converged = largest < 1e-5;
  out->transition = zeros(k * k);
  out->coefficients = zeros(k * p);
  out->variances = zeros(k);
  out->steady_state = zeros(k);
  out->expected_durations = zeros(k);
  out->parameters = zeros(d);
  out->standard_errors = zeros(d);
  out->filtered_probabilities = zeros(n * k);
  out->smoothed_probabilities = zeros(n * k);
  if (!out->transition || !out->coefficients || !out->variances || !out->steady_state || !out->expected_durations ||
      !out->parameters || !out->standard_errors || !out->filtered_probabilities || !out->smoothed_probabilities) {
    st = no_memory();
    goto done;
  }
  memcpy(out->transition, q.p, k * k * sizeof(double));
  memcpy(out->coefficients, q.beta, k * p * sizeof(double));
  memcpy(out->variances, q.var, k * sizeof(double));
  if ((st = steady_state(&m, q.p, out->steady_state)) != DATAMUNGE_OK) goto done;
  for (size_t s = 0; s < k; ++s) out->expected_durations[s] = 1 / (1 - q.p[s * k + s]);
  pack(&q, k, p, shared, out->parameters);
  {
    double loglik = 0;
    if ((st = hamilton(&m, &q, &loglik, predicted, filtered)) != DATAMUNGE_OK) goto done;
    out->log_likelihood = loglik;
    const double mm = (double)d;
    out->aic = -2 * loglik + 2 * mm;
    out->bic = -2 * loglik + mm * log((double)n);
    kim(predicted, filtered, q.p, n, k, smooth);
    memcpy(out->filtered_probabilities, filtered, n * k * sizeof(double));
    memcpy(out->smoothed_probabilities, smooth, n * k * sizeof(double));
  }

  /* Numerical Hessian of the log likelihood in the natural (statsmodels) parameters. */
  {
    const double* par = out->parameters;
    for (size_t i = 0; i < d; ++i) {
      const double ap = fabs(par[i]);
      hstep[i] = 1e-4 * (ap < 1e-2 ? 1e-2 : ap);
    }
    double f0 = 0;
    if ((st = natural_ll(&m, par, &hq, &f0)) != DATAMUNGE_OK) goto done;
    memcpy(v, par, d * sizeof(double));
    for (size_t i = 0; i < d; ++i) {
      double fp = 0, fm = 0;
      v[i] = par[i] + hstep[i];
      if ((st = natural_ll(&m, v, &hq, &fp)) != DATAMUNGE_OK) goto done;
      v[i] = par[i] - hstep[i];
      if ((st = natural_ll(&m, v, &hq, &fm)) != DATAMUNGE_OK) goto done;
      v[i] = par[i];
      hess[i * d + i] = (fp - 2 * f0 + fm) / (hstep[i] * hstep[i]);
      for (size_t j = 0; j < i; ++j) {
        static const int signs[2] = {1, -1};
        double sum = 0;
        for (int ai = 0; ai < 2; ++ai)
          for (int bi = 0; bi < 2; ++bi) {
            const int a = signs[ai], b = signs[bi];
            v[i] = par[i] + a * hstep[i];
            v[j] = par[j] + b * hstep[j];
            double l = 0;
            if ((st = natural_ll(&m, v, &hq, &l)) != DATAMUNGE_OK) goto done;
            sum += a * b * l;
          }
        v[i] = par[i];
        v[j] = par[j];
        hess[i * d + j] = hess[j * d + i] = sum / (4 * hstep[i] * hstep[j]);
      }
    }
    for (size_t i = 0; i < d; ++i) out->standard_errors[i] = NAN;
    if (lu_inverse(hess, d, cov) == DATAMUNGE_OK) /* the C++ catches std::exception */
      for (size_t i = 0; i < d; ++i)
        out->standard_errors[i] = -cov[i * d + i] > 0 ? sqrt(-cov[i * d + i]) : NAN;
  }
done:
  params_free(&q);
  params_free(&next);
  params_free(&hq);
  params_free(&m.scratch);
  datamunge_free(design);
  datamunge_free(predicted);
  datamunge_free(filtered);
  datamunge_free(smooth);
  datamunge_free(counts);
  datamunge_free(xtx);
  datamunge_free(xty);
  datamunge_free(ols);
  datamunge_free(inv);
  datamunge_free(resid);
  datamunge_free(u);
  datamunge_free(g);
  datamunge_free(gp);
  datamunge_free(gm);
  datamunge_free(z);
  datamunge_free(h);
  datamunge_free(delta);
  datamunge_free(hstep);
  datamunge_free(v);
  datamunge_free(hess);
  datamunge_free(cov);
  datamunge_free(m.a);
  datamunge_free(m.ata);
  datamunge_free(m.rhs);
  datamunge_free(m.inv);
  datamunge_free(m.prob);
  datamunge_free(m.pred);
  datamunge_free(m.joint);
  datamunge_free(m.z);
  datamunge_free(m.grad);
  if (st != DATAMUNGE_OK) datamunge_stats_MarkovSwitchingFit_clear(out);
  return st;
}
