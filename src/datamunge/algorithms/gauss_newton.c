/** @file gauss_newton.c
 *  @brief Undamped Gauss-Newton curve fitting with column-scaled QR steps. */
#include <datamunge/algorithms/gauss_newton.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status gn_finite(long double value, double* out) {
  const double x = (double)value;
  if (!isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gauss_newton: nonfinite/unrepresentable model or arithmetic");
  if (out) *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "gauss_newton: out of memory"); }

static double* dalloc(size_t n) { return (double*)datamunge_calloc(n ? n : 1, sizeof(double)); }

void datamunge_algorithms_GaussNewtonLinearization_clear(datamunge_algorithms_GaussNewtonLinearization* lin) {
  if (!lin) return;
  datamunge_free(lin->residuals);
  datamunge_free(lin->jacobian);
  datamunge_free(lin->step);
  memset(lin, 0, sizeof *lin);
}

void datamunge_algorithms_GaussNewtonResult_clear(datamunge_algorithms_GaussNewtonResult* r) {
  if (!r) return;
  datamunge_free(r->params);
  datamunge_free(r->residuals);
  if (r->history)
    for (size_t i = 0; i < r->history_count; ++i) datamunge_free(r->history[i].params);
  datamunge_free(r->history);
  memset(r, 0, sizeof *r);
}

static datamunge_status validate(const double* xs, const double* ys, size_t n, const double* params, size_t p) {
  if (n == 0 || p == 0 || p > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gauss_newton: require equal nonempty x/y, and 1..observations parameters");
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(gn_finite(xs[i], NULL));
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(gn_finite(ys[i], NULL));
  for (size_t j = 0; j < p; ++j) DATAMUNGE_TRY(gn_finite(params[j], NULL));
  return DATAMUNGE_OK;
}

/** @brief Central-difference Jacobian row; @p plus and @p minus are p-element scratch arrays. */
static datamunge_status numeric_row(const datamunge_algorithms_GaussNewtonModel* model, const double* p, size_t np,
                                    double x, double* plus, double* minus, double* row) {
  for (size_t j = 0; j < np; ++j) {
    const double ap = fabs(p[j]);
    const double h = cbrt(DBL_EPSILON) * (1. < ap ? ap : 1.);
    memcpy(plus, p, np * sizeof(double));
    memcpy(minus, p, np * sizeof(double));
    DATAMUNGE_TRY(gn_finite((long double)p[j] + h, &plus[j]));
    DATAMUNGE_TRY(gn_finite((long double)p[j] - h, &minus[j]));
    double a = 0, b = 0;
    DATAMUNGE_TRY(model->value(model->self, plus, np, x, &a));
    DATAMUNGE_TRY(gn_finite(a, &a));
    DATAMUNGE_TRY(model->value(model->self, minus, np, x, &b));
    DATAMUNGE_TRY(gn_finite(b, &b));
    DATAMUNGE_TRY(gn_finite(((long double)a - b) / ((long double)plus[j] - minus[j]), &row[j]));
  }
  return DATAMUNGE_OK;
}

/** @brief Fills the step and summaries of @p out from its residuals and Jacobian. */
static datamunge_status finish(datamunge_algorithms_GaussNewtonLinearization* out) {
  const size_t m = out->n, n = out->p;
  datamunge_status s = DATAMUNGE_OK;
  double *scaled = dalloc(m * n), *norms = dalloc(n), *rhs = dalloc(m), *Q = dalloc(m * m), *R = dalloc(m * n);
  if (!scaled || !norms || !rhs || !Q || !R) {
    s = oom();
    goto done;
  }
  memcpy(scaled, out->jacobian, m * n * sizeof(double));
  {
    long double sse = 0;
    for (size_t i = 0; i < m; ++i) {
      rhs[i] = -out->residuals[i];
      sse += (long double)rhs[i] * rhs[i];
    }
    if ((s = gn_finite(sse, &out->sse)) != DATAMUNGE_OK) goto done;
  }
  for (size_t j = 0; j < n; ++j) {
    double norm = 0;
    long double gradient = 0;
    for (size_t i = 0; i < m; ++i) {
      norm = hypot(norm, out->jacobian[i * n + j]);
      gradient += (long double)out->jacobian[i * n + j] * out->residuals[i];
    }
    double g = 0;
    if ((s = gn_finite(norm, &norms[j])) != DATAMUNGE_OK || (s = gn_finite(gradient, &g)) != DATAMUNGE_OK) goto done;
    const double ag = fabs(g);
    out->gradient_inf = out->gradient_inf < ag ? ag : out->gradient_inf;
    if (norm == 0) {
      s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gauss_newton: zero Jacobian column (rank deficient)");
      goto done;
    }
    for (size_t i = 0; i < m; ++i) scaled[i * n + j] /= norm;
  }
  if ((s = datamunge_linalg_qr_f64(datamunge_cmat_f64_of(scaled, m, n), datamunge_mat_f64_of(Q, m, m),
                                   datamunge_mat_f64_of(R, m, n))) != DATAMUNGE_OK)
    goto done;
  if (!datamunge_linalg_QRDecomposition_is_full_rank_f64(datamunge_cmat_f64_of(Q, m, m), datamunge_cmat_f64_of(R, m, n),
                                                         -1)) {
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gauss_newton: scaled Jacobian is numerically rank deficient");
    goto done;
  }
  if ((s = datamunge_linalg_QRDecomposition_solve_f64(datamunge_cmat_f64_of(Q, m, m), datamunge_cmat_f64_of(R, m, n),
                                                      datamunge_cvec_f64_of(rhs, m),
                                                      datamunge_vec_f64_of(out->step, n))) != DATAMUNGE_OK)
    goto done;
  for (size_t j = 0; j < n; ++j)
    if ((s = gn_finite((long double)out->step[j] / norms[j], &out->step[j])) != DATAMUNGE_OK) goto done;
  {
    long double predicted = 0;
    for (size_t i = 0; i < m; ++i) {
      long double r = out->residuals[i];
      for (size_t j = 0; j < n; ++j) r += (long double)out->jacobian[i * n + j] * out->step[j];
      predicted += r * r;
    }
    s = gn_finite(predicted, &out->linearized_sse);
  }
done:
  datamunge_free(scaled);
  datamunge_free(norms);
  datamunge_free(rhs);
  datamunge_free(Q);
  datamunge_free(R);
  return s;
}

datamunge_status datamunge_algorithms_gauss_newton_linearize(const datamunge_algorithms_GaussNewtonModel* model,
                                                             const double* xs, const double* ys, size_t n,
                                                             const double* params, size_t p,
                                                             datamunge_algorithms_GaussNewtonLinearization* out) {
  DATAMUNGE_TRY(validate(xs, ys, n, params, p));
  datamunge_algorithms_GaussNewtonLinearization r;
  memset(&r, 0, sizeof r);
  r.n = n;
  r.p = p;
  datamunge_status s = DATAMUNGE_OK;
  double *plus = NULL, *minus = NULL;
  r.residuals = dalloc(n);
  r.jacobian = dalloc(n * p);
  r.step = dalloc(p);
  if (!model->jacobian) {
    plus = dalloc(p);
    minus = dalloc(p);
  }
  if (!r.residuals || !r.jacobian || !r.step || (!model->jacobian && (!plus || !minus))) {
    s = oom();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    double v = 0;
    if ((s = model->value(model->self, params, p, xs[i], &v)) != DATAMUNGE_OK) goto done;
    if ((s = gn_finite(v, &v)) != DATAMUNGE_OK) goto done;
    if ((s = gn_finite((long double)v - ys[i], &r.residuals[i])) != DATAMUNGE_OK) goto done;
    double* row = r.jacobian + i * p;
    if (model->jacobian) {
      if ((s = model->jacobian(model->self, params, p, xs[i], row)) != DATAMUNGE_OK) goto done;
    } else if ((s = numeric_row(model, params, p, xs[i], plus, minus, row)) != DATAMUNGE_OK) {
      goto done;
    }
    for (size_t j = 0; j < p; ++j)
      if ((s = gn_finite(row[j], &row[j])) != DATAMUNGE_OK) goto done;
  }
  if ((s = finish(&r)) != DATAMUNGE_OK) goto done;
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_algorithms_GaussNewtonLinearization_clear(&r);
  datamunge_free(plus);
  datamunge_free(minus);
  return s;
}

static double gn_norm_raw(const double* x, size_t n) {
  double v = 0;
  for (size_t i = 0; i < n; ++i) v = hypot(v, x[i]);
  return v;
}

datamunge_status datamunge_algorithms_gauss_newton(const datamunge_algorithms_GaussNewtonModel* model,
                                                   const double* xs, const double* ys, size_t n,
                                                   const double* params0, size_t p, int max_iter, double tol,
                                                   datamunge_algorithms_GaussNewtonResult* out) {
  if (max_iter < 0 || !isfinite(tol) || tol <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gauss_newton: max_iter>=0 and finite tol>0 required");
  datamunge_algorithms_GaussNewtonResult r;
  memset(&r, 0, sizeof r);
  datamunge_algorithms_GaussNewtonLinearization local;
  memset(&local, 0, sizeof local);
  datamunge_status s = DATAMUNGE_OK;
  size_t cap = 0;
  r.p = p;
  r.n = n;
  r.params = dalloc(p);
  r.residuals = dalloc(n);
  if (!r.params || !r.residuals) {
    s = oom();
    goto done;
  }
  if (p) memcpy(r.params, params0, p * sizeof(double));
  double incoming = 0;
  for (;;) {
    datamunge_algorithms_GaussNewtonLinearization_clear(&local);
    if ((s = datamunge_algorithms_gauss_newton_linearize(model, xs, ys, n, r.params, p, &local)) != DATAMUNGE_OK)
      goto done;
    double next = 0;
    if ((s = gn_finite(gn_norm_raw(local.step, p), &next)) != DATAMUNGE_OK) goto done;
    r.sse = local.sse;
    memcpy(r.residuals, local.residuals, n * sizeof(double));
    if (r.history_count == cap) {
      const size_t nc = cap ? 2 * cap : 8;
      void* q = datamunge_realloc(r.history, nc * sizeof *r.history);
      if (!q) {
        s = oom();
        goto done;
      }
      r.history = (datamunge_algorithms_GaussNewtonIteration*)q;
      cap = nc;
    }
    datamunge_algorithms_GaussNewtonIteration* h = &r.history[r.history_count];
    memset(h, 0, sizeof *h);
    if (!(h->params = dalloc(p))) {
      s = oom();
      goto done;
    }
    ++r.history_count;
    h->iteration = r.iterations;
    memcpy(h->params, r.params, p * sizeof(double));
    h->sse = local.sse;
    h->gradient_inf = local.gradient_inf;
    h->step_norm = incoming;
    h->next_step_norm = next;
    h->linearized_sse = local.linearized_sse;
    r.step_tolerance_met = next <= tol;
    if (r.step_tolerance_met || r.iterations == max_iter) break;
    for (size_t j = 0; j < p; ++j)
      if ((s = gn_finite((long double)r.params[j] + local.step[j], &r.params[j])) != DATAMUNGE_OK) goto done;
    incoming = next;
    ++r.iterations;
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_algorithms_GaussNewtonLinearization_clear(&local);
  datamunge_algorithms_GaussNewtonResult_clear(&r);
  return s;
}
