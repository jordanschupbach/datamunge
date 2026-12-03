/** @file linear_solvers.c
 *  @brief Dense and matrix-free biconjugate gradient (linear_solvers.h). */
#include <datamunge/algorithms/linear_solvers.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "biconjugate_gradient: out of memory"); }

static double dot(const double* a, const double* b, size_t n) {
  double s = 0.0;
  size_t i;
  for (i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

void datamunge_algorithms_IterativeSolution_free(datamunge_algorithms_IterativeSolution* s) {
  if (!s) return;
  datamunge_free(s->x);
  s->x = NULL;
  s->x_size = 0;
}

void datamunge_algorithms_BiCGResult_free(datamunge_algorithms_BiCGResult* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->residual_history);
  r->x = NULL;
  r->x_size = 0;
  r->residual_history = NULL;
  r->residual_count = 0;
}

datamunge_status datamunge_algorithms_biconjugate_gradient(const double* const* a, const size_t* widths, size_t n,
                                                          const double* b, size_t b_size, int max_iter, double tol,
                                                          datamunge_algorithms_IterativeSolution* out) {
  double *work, *x, *r, *rt, *p, *pt, *Ap, *Atp, rho_old;
  size_t i, j;
  int it;
  memset(out, 0, sizeof(*out));
  if (b_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "biconjugate_gradient: b must have one entry per row");
  for (i = 0; i < n; ++i)
    if (widths[i] < n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "biconjugate_gradient: each row needs n entries");
  if (!n) return DATAMUNGE_OK;
  x = (double*)datamunge_alloc(n * sizeof(double));
  work = (double*)datamunge_alloc(6 * n * sizeof(double));
  if (!x || !work) {
    datamunge_free(x);
    datamunge_free(work);
    return no_memory();
  }
  r = work;
  rt = r + n;
  p = rt + n;
  pt = p + n;
  Ap = pt + n;
  Atp = Ap + n;
  for (i = 0; i < n; ++i) {
    x[i] = 0.0;
    r[i] = rt[i] = p[i] = pt[i] = b[i];
  }
  rho_old = dot(rt, r, n);
  for (it = 1; it <= max_iter; ++it) {
    double pAp, alpha, rho_new, beta;
    for (i = 0; i < n; ++i) {
      Ap[i] = 0.0;
      Atp[i] = 0.0;
    }
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j) Ap[i] += a[i][j] * p[j];
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j) Atp[j] += a[i][j] * pt[i];
    pAp = dot(pt, Ap, n);
    if (fabs(pAp) < 1e-30) break;
    alpha = rho_old / pAp;
    for (i = 0; i < n; ++i) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rt[i] -= alpha * Atp[i];
    }
    out->iterations = it;
    out->residual = sqrt(dot(r, r, n));
    if (out->residual < tol) {
      out->converged = true;
      break;
    }
    rho_new = dot(rt, r, n);
    if (fabs(rho_new) < 1e-30) break;
    beta = rho_new / rho_old;
    for (i = 0; i < n; ++i) {
      p[i] = r[i] + beta * p[i];
      pt[i] = rt[i] + beta * pt[i];
    }
    rho_old = rho_new;
  }
  datamunge_free(work);
  out->x = x;
  out->x_size = n;
  return DATAMUNGE_OK;
}

static datamunge_status push_history(datamunge_algorithms_BiCGResult* out, size_t* cap, double v) {
  if (out->residual_count == *cap) {
    const size_t next = *cap ? *cap * 2 : 16;
    void* q = datamunge_realloc(out->residual_history, next * sizeof(double));
    if (!q) return no_memory();
    out->residual_history = (double*)q;
    *cap = next;
  }
  out->residual_history[out->residual_count++] = v;
  return DATAMUNGE_OK;
}

static datamunge_status bicg(datamunge_algorithms_LinearOperator apply, datamunge_algorithms_LinearOperator apply_t,
                             void* user, const double* b, size_t n, int max_iter, double tol, const double* shadow,
                             double* work, datamunge_algorithms_BiCGResult* out) {
  double *r = work, *rt = r + n, *p = rt + n, *pt = p + n, *Ap = pt + n, *Atp = Ap + n;
  size_t cap = 0, i;
  const double bnorm = sqrt(dot(b, b, n));
  double rt0, rho;
  int it;
  if (bnorm == 0.0) {
    out->converged = true;
    return push_history(out, &cap, 0.0);
  }
  for (i = 0; i < n; ++i) {
    r[i] = p[i] = b[i];
    rt[i] = pt[i] = shadow ? shadow[i] : b[i];
  }
  rt0 = sqrt(dot(rt, rt, n));
  rho = dot(rt, r, n);
  if (fabs(rho) <= 1e-15 * rt0 * bnorm) {
    out->breakdown = true;
    return push_history(out, &cap, 1.0);
  }
  DATAMUNGE_TRY(push_history(out, &cap, 1.0));
  for (it = 1; it <= max_iter; ++it) {
    size_t ap_size = n, atp_size = n;
    double pAp, alpha, rel, rho_new, rt_norm, beta;
    DATAMUNGE_TRY(apply(user, p, n, Ap, &ap_size));
    DATAMUNGE_TRY(apply_t(user, pt, n, Atp, &atp_size));
    out->products += 2;
    if (ap_size != n || atp_size != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "biconjugate_gradient: the operators must return vectors of the size of b");
    pAp = dot(pt, Ap, n);
    if (fabs(pAp) <= 1e-300 + 1e-15 * sqrt(dot(pt, pt, n) * dot(Ap, Ap, n))) {
      out->breakdown = true;
      break;
    }
    alpha = rho / pAp;
    for (i = 0; i < n; ++i) {
      out->x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rt[i] -= alpha * Atp[i];
    }
    out->iterations = it;
    rel = sqrt(dot(r, r, n)) / bnorm;
    DATAMUNGE_TRY(push_history(out, &cap, rel));
    if (rel <= tol) {
      out->converged = true;
      break;
    }
    rho_new = dot(rt, r, n);
    rt_norm = sqrt(dot(rt, rt, n));
    /* a shadow that collapses far faster than the residual is a serious breakdown in disguise */
    if (rt_norm <= 1e-10 * rel * rt0 || fabs(rho_new) <= 1e-300 + 1e-15 * rt_norm * sqrt(dot(r, r, n))) {
      out->breakdown = true;
      break;
    }
    beta = rho_new / rho;
    for (i = 0; i < n; ++i) {
      p[i] = r[i] + beta * p[i];
      pt[i] = rt[i] + beta * pt[i];
    }
    rho = rho_new;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_biconjugate_gradient_operator(
    datamunge_algorithms_LinearOperator apply, datamunge_algorithms_LinearOperator apply_transpose, void* user,
    const double* b, size_t n, int max_iter, double tol, const double* shadow, size_t shadow_size,
    datamunge_algorithms_BiCGResult* out) {
  double* work;
  datamunge_status st;
  size_t i;
  memset(out, 0, sizeof(*out));
  if (shadow_size != 0 && shadow_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "biconjugate_gradient: the shadow residual must have the size of b");
  out->x = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  work = (double*)datamunge_alloc((n ? 6 * n : 1) * sizeof(double));
  if (!out->x || !work) {
    datamunge_free(work);
    datamunge_algorithms_BiCGResult_free(out);
    return no_memory();
  }
  for (i = 0; i < n; ++i) out->x[i] = 0.0;
  out->x_size = n;
  st = bicg(apply, apply_transpose, user, b, n, max_iter, tol, shadow_size ? shadow : NULL, work, out);
  datamunge_free(work);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BiCGResult_free(out);
    memset(out, 0, sizeof(*out));
  }
  return st;
}
