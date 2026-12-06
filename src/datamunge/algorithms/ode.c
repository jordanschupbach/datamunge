/** @file ode.c
 *  @brief Backward Euler (fixed and adaptive) and one-step stability functions. */
#include <datamunge/algorithms/ode.h>

#include <datamunge/base/alloc.h>

#include "../base/platform/complex.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Workspace of one implicit step. */
typedef struct ode_work {
  size_t dim;     /**< State size. */
  double* fy;     /**< Callback output. */
  double* G;      /**< Residual. */
  double* J;      /**< Jacobian, row-major. */
  double** rows;  /**< Row pointers into J (swapped by pivoting). */
  double* Yp;     /**< Forward perturbation. */
  double* Ym;     /**< Backward perturbation. */
  double* fp;     /**< f at Yp. */
  double* fm;     /**< f at Ym. */
  double* b;      /**< Right-hand side / solution. */
  double* dY;     /**< Newton update. */
  long* f_evaluations; /**< Optional call counter. */
} ode_work;

/** @brief Allocates the workspace. */
static datamunge_status ode_work_init(ode_work* w, size_t dim) {
  memset(w, 0, sizeof *w);
  w->dim = dim;
  const size_t n = dim ? dim : 1;
  if (n > SIZE_MAX / sizeof(double) / n) return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
  w->fy = (double*)datamunge_calloc(n, sizeof(double));
  w->G = (double*)datamunge_calloc(n, sizeof(double));
  w->J = (double*)datamunge_calloc(n * n, sizeof(double));
  w->rows = (double**)datamunge_calloc(n, sizeof(double*));
  w->Yp = (double*)datamunge_calloc(n, sizeof(double));
  w->Ym = (double*)datamunge_calloc(n, sizeof(double));
  w->fp = (double*)datamunge_calloc(n, sizeof(double));
  w->fm = (double*)datamunge_calloc(n, sizeof(double));
  w->b = (double*)datamunge_calloc(n, sizeof(double));
  w->dY = (double*)datamunge_calloc(n, sizeof(double));
  if (!w->fy || !w->G || !w->J || !w->rows || !w->Yp || !w->Ym || !w->fp || !w->fm || !w->b || !w->dY)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Releases the workspace. */
static void ode_work_free(ode_work* w) {
  datamunge_free(w->fy);
  datamunge_free(w->G);
  datamunge_free(w->J);
  datamunge_free(w->rows);
  datamunge_free(w->Yp);
  datamunge_free(w->Ym);
  datamunge_free(w->fp);
  datamunge_free(w->fm);
  datamunge_free(w->b);
  datamunge_free(w->dY);
}

/** @brief Calls f, counting when requested. */
static datamunge_status ode_call(datamunge_algorithms_OdeSystem f, void* user, ode_work* w, double t, const double* y,
                                 double* out) {
  if (w->f_evaluations) ++*w->f_evaluations;
  return f(t, y, w->dim, out, user);
}

/** @brief Largest absolute entry. */
static double ode_norm_inf(const double* a, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double x = fabs(a[i]);
    if (m < x) m = x;
  }
  return m;
}

/** @brief Solves rows * x = b in place (b receives x) by Gauss-Jordan elimination with partial pivoting;
 *         a zero pivot leaves its column and gives a zero component. */
static void ode_solve_dense(double** A, double* b, double* x, size_t n) {
  for (size_t c = 0; c < n; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < n; ++r)
      if (fabs(A[r][c]) > fabs(A[piv][c])) piv = r;
    double* tr = A[c];
    A[c] = A[piv];
    A[piv] = tr;
    const double tb = b[c];
    b[c] = b[piv];
    b[piv] = tb;
    const double d = A[c][c];
    if (d == 0.0) continue;
    for (size_t r = 0; r < n; ++r) {
      if (r == c) continue;
      const double factor = A[r][c] / d;
      for (size_t k = c; k < n; ++k) A[r][k] -= factor * A[c][k];
      b[r] -= factor * b[c];
    }
  }
  for (size_t i = 0; i < n; ++i) x[i] = (A[i][i] != 0.0) ? b[i] / A[i][i] : 0.0;
}

/** @brief One backward Euler step of size h from (t, y) into Y (Y must not alias y). */
static datamunge_status ode_implicit_step(datamunge_algorithms_OdeSystem f, void* user, ode_work* w, double t,
                                          const double* y, double h, double tol, int max_iter, long* iterations,
                                          double* Y) {
  const size_t dim = w->dim;
  const double tn1 = t + h;
  DATAMUNGE_TRY(ode_call(f, user, w, t, y, w->fy));
  for (size_t i = 0; i < dim; ++i) Y[i] = y[i] + h * w->fy[i];
  for (int it = 0; it < max_iter; ++it) {
    DATAMUNGE_TRY(ode_call(f, user, w, tn1, Y, w->fy));
    for (size_t i = 0; i < dim; ++i) w->G[i] = Y[i] - y[i] - h * w->fy[i];
    if (ode_norm_inf(w->G, dim) < tol) break;
    if (iterations) ++*iterations;
    for (size_t i = 0; i < dim; ++i) w->rows[i] = w->J + i * dim;
    for (size_t j = 0; j < dim; ++j) {
      const double a = fabs(Y[j]);
      const double eps = 6e-6 * (1.0 < a ? a : 1.0);
      memcpy(w->Yp, Y, dim * sizeof(double));
      memcpy(w->Ym, Y, dim * sizeof(double));
      w->Yp[j] += eps;
      w->Ym[j] -= eps;
      DATAMUNGE_TRY(ode_call(f, user, w, tn1, w->Yp, w->fp));
      DATAMUNGE_TRY(ode_call(f, user, w, tn1, w->Ym, w->fm));
      for (size_t i = 0; i < dim; ++i) w->rows[i][j] = (i == j ? 1.0 : 0.0) - h * (w->fp[i] - w->fm[i]) / (2 * eps);
    }
    for (size_t i = 0; i < dim; ++i) w->b[i] = -w->G[i];
    ode_solve_dense(w->rows, w->b, w->dY, dim);
    for (size_t i = 0; i < dim; ++i) Y[i] += w->dY[i];
    if (ode_norm_inf(w->dY, dim) < tol) break;
  }
  return DATAMUNGE_OK;
}

/** @brief Growable sampled solution. */
typedef struct ode_samples {
  datamunge_algorithms_OdeSolution* s; /**< Destination. */
  size_t cap;                          /**< Allocated samples. */
} ode_samples;

/** @brief Appends (t, y). */
static datamunge_status ode_push(ode_samples* p, double t, const double* y) {
  datamunge_algorithms_OdeSolution* s = p->s;
  if (s->count == p->cap) {
    const size_t cap = p->cap ? p->cap * 2 : 16;
    const size_t row = s->dim ? s->dim : 1;
    if (cap > SIZE_MAX / sizeof(double) / row) return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
    double* nt = (double*)datamunge_realloc(s->t, cap * sizeof(double));
    if (!nt) return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
    s->t = nt;
    double* ny = (double*)datamunge_realloc(s->y, cap * row * sizeof(double));
    if (!ny) return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
    s->y = ny;
    p->cap = cap;
  }
  s->t[s->count] = t;
  if (s->dim) memcpy(s->y + s->count * s->dim, y, s->dim * sizeof(double));
  ++s->count;
  return DATAMUNGE_OK;
}

/** @brief Frees a solution's arrays. */
static void ode_solution_free(datamunge_algorithms_OdeSolution* s) {
  datamunge_free(s->t);
  datamunge_free(s->y);
  s->t = s->y = NULL;
  s->count = 0;
}

datamunge_status datamunge_algorithms_backward_euler(datamunge_algorithms_OdeSystem f, void* user, const double* y0,
                                                     size_t dim, double t0, double t1, int steps, double newton_tol,
                                                     int newton_max_iter, datamunge_algorithms_OdeSolution* out) {
  memset(out, 0, sizeof *out);
  out->dim = dim;
  ode_work w;
  ode_samples p = {out, 0};
  datamunge_status s = ode_work_init(&w, dim);
  double* y = (double*)datamunge_calloc(dim ? dim : 1, sizeof(double));
  double* Y = (double*)datamunge_calloc(dim ? dim : 1, sizeof(double));
  if (s == DATAMUNGE_OK && (!y || !Y)) s = datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
  if (s == DATAMUNGE_OK) {
    const double h = (t1 - t0) / steps;
    if (dim) memcpy(y, y0, dim * sizeof(double));
    s = ode_push(&p, t0, y);
    for (int n = 0; n < steps && s == DATAMUNGE_OK; ++n) {
      s = ode_implicit_step(f, user, &w, t0 + n * h, y, h, newton_tol, newton_max_iter, NULL, Y);
      if (s != DATAMUNGE_OK) break;
      double* tmp = y;
      y = Y;
      Y = tmp;
      s = ode_push(&p, t0 + (n + 1) * h, y);
    }
  }
  datamunge_free(y);
  datamunge_free(Y);
  ode_work_free(&w);
  if (s != DATAMUNGE_OK) ode_solution_free(out);
  return s;
}

void datamunge_algorithms_AdaptiveOdeResult_free(datamunge_algorithms_AdaptiveOdeResult* r) {
  if (!r) return;
  ode_solution_free(&r->solution);
  datamunge_free(r->step_sizes);
  memset(r, 0, sizeof *r);
}

/** @brief The adaptive driver; the caller frees @p out on failure. */
static datamunge_status ode_adaptive(datamunge_algorithms_OdeSystem f, void* user, const double* y0, size_t dim,
                                     double t0, double t1, double rtol, double atol, double h0, double h_max,
                                     ode_work* w, double* const bufs[4], datamunge_algorithms_AdaptiveOdeResult* out) {
  double *y = bufs[0], *full = bufs[1], *half = bufs[2], *two = bufs[3];
  w->f_evaluations = &out->f_evaluations;
  ode_samples p = {&out->solution, 0};
  size_t step_cap = 0;
  if (dim) memcpy(y, y0, dim * sizeof(double));
  double t = t0, h = h_max < h0 ? h_max : h0;
  DATAMUNGE_TRY(ode_push(&p, t, y));
  const double newton_tol = 0.01 * atol < 1e-12 ? 0.01 * atol : 1e-12;
  while (t < t1) {
    if (t + h > t1) h = t1 - t;
    DATAMUNGE_TRY(ode_implicit_step(f, user, w, t, y, h, newton_tol, 50, &out->newton_iterations, full));
    DATAMUNGE_TRY(ode_implicit_step(f, user, w, t, y, h / 2, newton_tol, 50, &out->newton_iterations, half));
    DATAMUNGE_TRY(ode_implicit_step(f, user, w, t + h / 2, half, h / 2, newton_tol, 50, &out->newton_iterations, two));
    double err = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      const double e = fabs(two[i] - full[i]) / (atol + rtol * fabs(two[i]));
      if (err < e) err = e;
    }
    const double at = fabs(t);
    if (err <= 1.0 || h < 1e-14 * (1.0 < at ? at : 1.0)) {
      t += h;
      if (dim) memcpy(y, two, dim * sizeof(double));
      DATAMUNGE_TRY(ode_push(&p, t, y));
      if (out->step_count == step_cap) {
        const size_t cap = step_cap ? step_cap * 2 : 16;
        double* s = (double*)datamunge_realloc(out->step_sizes, cap * sizeof(double));
        if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
        out->step_sizes = s;
        step_cap = cap;
      }
      out->step_sizes[out->step_count++] = h;
      ++out->accepted;
    } else {
      ++out->rejected;
    }
    const double scale = err > 0 ? 0.9 / sqrt(err) : 2.0;
    const double lo = scale < 0.2 ? 0.2 : scale; /* std::clamp(scale, 0.2, 2.0) */
    const double factor = 2.0 < lo ? 2.0 : lo;
    const double next = h * factor;
    h = next < h_max ? next : h_max; /* std::min(h_max, next) */
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_backward_euler_adaptive(datamunge_algorithms_OdeSystem f, void* user,
                                                              const double* y0, size_t dim, double t0, double t1,
                                                              double rtol, double atol, double h0, double h_max,
                                                              datamunge_algorithms_AdaptiveOdeResult* out) {
  memset(out, 0, sizeof *out);
  out->solution.dim = dim;
  if (!(t1 > t0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backward_euler_adaptive: t1 must exceed t0");
  if (!(rtol > 0) || !(atol > 0) || !(h0 > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backward_euler_adaptive: tolerances and h0 must be positive");
  ode_work w;
  datamunge_status s = ode_work_init(&w, dim);
  double* bufs[4];
  for (int i = 0; i < 4; ++i) bufs[i] = (double*)datamunge_calloc(dim ? dim : 1, sizeof(double));
  if (s == DATAMUNGE_OK && (!bufs[0] || !bufs[1] || !bufs[2] || !bufs[3]))
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "ode: out of memory");
  if (s == DATAMUNGE_OK) s = ode_adaptive(f, user, y0, dim, t0, t1, rtol, atol, h0, h_max, &w, bufs, out);
  for (int i = 0; i < 4; ++i) datamunge_free(bufs[i]);
  ode_work_free(&w);
  if (s != DATAMUNGE_OK) datamunge_algorithms_AdaptiveOdeResult_free(out);
  return s;
}

datamunge_algorithms_OdeComplex datamunge_algorithms_stability_function(datamunge_algorithms_OdeMethod method,
                                                                        datamunge_algorithms_OdeComplex zc) {
  /* Each operation is written in the form std::complex<double> uses: real + complex adds to the real
   * part only, real - complex is (x - re, -im), complex / real divides both parts, real / complex is
   * (x + 0i) / complex; complex products and quotients are the Annex G operations. */
  const datamunge_complex z = datamunge_complex_make(zc.re, zc.im);
  datamunge_complex r;
  switch (method) {
    case DATAMUNGE_ALGORITHMS_ODE_FORWARD_EULER: r = datamunge_complex_make(1.0 + zc.re, zc.im); break;
    case DATAMUNGE_ALGORITHMS_ODE_BACKWARD_EULER: r = datamunge_complex_div(datamunge_complex_make(1.0, 0.0), datamunge_complex_make(1.0 - zc.re, -zc.im)); break;
    case DATAMUNGE_ALGORITHMS_ODE_TRAPEZOIDAL: {
      const double hr = zc.re / 2.0, hi = zc.im / 2.0;
      r = datamunge_complex_div(datamunge_complex_make(1.0 + hr, hi), datamunge_complex_make(1.0 - hr, -hi));
      break;
    }
    case DATAMUNGE_ALGORITHMS_ODE_RUNGE_KUTTA4: {
      datamunge_complex v = datamunge_complex_make(1.0 / 6.0 + zc.re / 24.0, zc.im / 24.0);
      v = datamunge_complex_mul(z, v);
      v = datamunge_complex_make(0.5 + datamunge_complex_re(v), datamunge_complex_im(v));
      v = datamunge_complex_mul(z, v);
      v = datamunge_complex_make(1.0 + datamunge_complex_re(v), datamunge_complex_im(v));
      v = datamunge_complex_mul(z, v);
      r = datamunge_complex_make(1.0 + datamunge_complex_re(v), datamunge_complex_im(v));
      break;
    }
    default: r = datamunge_complex_make(0.0, 0.0); break;
  }
  datamunge_algorithms_OdeComplex out;
  out.re = datamunge_complex_re(r);
  out.im = datamunge_complex_im(r);
  return out;
}
