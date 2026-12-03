/** @file point_pattern.c
 *  @brief Edge-correction weights and pair sums for K, L and the pair correlation function, G and F,
 *         CSR envelopes, kernel intensity, and Berman-Turner Poisson intensity regression. */
#include <datamunge/stats/point_pattern.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define PT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static const double PI = 3.141592653589793238462643383279502884;
static const double SQRT2 = 1.414213562373095048801688724209698079;

static void* alloc_n(size_t count, size_t size) {
  if (size != 0 && count > SIZE_MAX / size) return NULL;
  return datamunge_calloc(count == 0 ? 1 : count, size);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "point pattern: out of memory"); }

double datamunge_stats_RectangleWindow_area(const datamunge_stats_RectangleWindow* w) {
  return (w->xmax - w->xmin) * (w->ymax - w->ymin);
}

static int window_ok(const datamunge_stats_RectangleWindow* w) {
  return w->xmax > w->xmin && w->ymax > w->ymin && isfinite(datamunge_stats_RectangleWindow_area(w));
}

static int inside(const datamunge_stats_RectangleWindow* w, double x, double y) {
  return x >= w->xmin && x <= w->xmax && y >= w->ymin && y <= w->ymax;
}

static datamunge_status validate(datamunge_cmat_f64 p, const datamunge_stats_RectangleWindow* w, const double* r,
                                 size_t nr) {
  if (!window_ok(w))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point pattern: the window must have positive finite area");
  if (p.rows < 2 || p.cols != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point pattern: need an n-by-2 matrix with at least two points");
  for (size_t i = 0; i < p.rows; ++i)
    if (!inside(w, PT(p, i, 0), PT(p, i, 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point pattern: all points must lie inside the window");
  for (size_t k = 0; k < nr; ++k)
    if (!(r[k] >= 0 && isfinite(r[k])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point pattern: distances must be nonnegative and finite");
  return DATAMUNGE_OK;
}

static double translation_weight(const datamunge_stats_RectangleWindow* w, double dx, double dy) {
  const double a = (w->xmax - w->xmin) - fabs(dx), b = (w->ymax - w->ymin) - fabs(dy);
  return datamunge_stats_RectangleWindow_area(w) / (a * b);
}

typedef struct {
  double lo, hi;
} Arc;

static void add_arc(Arc* out, size_t* count, double centre, double dist, double d) {
  if (dist >= d) return;
  const double ratio = dist / d;
  const double a = acos(-1.0 < ratio ? ratio : -1.0);
  double lo = centre - a, hi = centre + a;
  if (lo < 0) {
    out[*count].lo = lo + 2 * PI, out[*count].hi = 2 * PI, ++*count;
    lo = 0;
  }
  if (hi > 2 * PI) {
    out[*count].lo = 0, out[*count].hi = hi - 2 * PI, ++*count;
    hi = 2 * PI;
  }
  out[*count].lo = lo, out[*count].hi = hi, ++*count;
}

static int arc_less(Arc a, Arc b) { return a.lo < b.lo || (!(b.lo < a.lo) && a.hi < b.hi); }

static double isotropic_weight(const datamunge_stats_RectangleWindow* w, double x, double y, double d) {
  if (d <= 0) return 1.0;
  Arc out[12];
  size_t count = 0;
  add_arc(out, &count, 0, w->xmax - x, d);
  add_arc(out, &count, PI / 2, w->ymax - y, d);
  add_arc(out, &count, PI, x - w->xmin, d);
  add_arc(out, &count, 3 * PI / 2, y - w->ymin, d);
  for (size_t i = 1; i < count; ++i) { /* insertion sort: pairs ordered lexicographically */
    const Arc v = out[i];
    size_t j = i;
    for (; j > 0 && arc_less(v, out[j - 1]); --j) out[j] = out[j - 1];
    out[j] = v;
  }
  double excluded = 0, cur_lo = -1, cur_hi = -1;
  for (size_t i = 0; i < count; ++i) {
    if (out[i].lo > cur_hi) {
      if (cur_hi > cur_lo) excluded += cur_hi - cur_lo;
      cur_lo = out[i].lo;
      cur_hi = out[i].hi;
    } else {
      cur_hi = cur_hi < out[i].hi ? out[i].hi : cur_hi;
    }
  }
  if (cur_hi > cur_lo) excluded += cur_hi - cur_lo;
  const double in = 1 - excluded / (2 * PI);
  if (in <= 0.01) return 100.0;
  const double inv = 1 / in;
  return inv < 100.0 ? inv : 100.0;
}

static double pair_weight(datamunge_cmat_f64 p, const datamunge_stats_RectangleWindow* w, size_t i, size_t j, double d,
                          datamunge_stats_EdgeCorrection c) {
  switch (c) {
    case DATAMUNGE_STATS_EDGE_TRANSLATION:
      return translation_weight(w, PT(p, i, 0) - PT(p, j, 0), PT(p, i, 1) - PT(p, j, 1));
    case DATAMUNGE_STATS_EDGE_ISOTROPIC: return isotropic_weight(w, PT(p, i, 0), PT(p, i, 1), d);
    default: return 1.0;
  }
}

static double max_of(const double* r, size_t nr) {
  if (nr == 0) return 0.0;
  double m = r[0];
  for (size_t k = 1; k < nr; ++k)
    if (m < r[k]) m = r[k];
  return m;
}

static double boundary_distance(const datamunge_stats_RectangleWindow* w, double x, double y) {
  double m = x - w->xmin;
  const double b = w->xmax - x, c = y - w->ymin, d = w->ymax - y;
  if (b < m) m = b;
  if (c < m) m = c;
  if (d < m) m = d;
  return m;
}

datamunge_status datamunge_stats_ripley_k(datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
                                          const double* r, size_t nr, datamunge_stats_EdgeCorrection correction,
                                          double* out) {
  DATAMUNGE_TRY(validate(points, window, r, nr));
  const size_t n = points.rows;
  const double nd = (double)n, area = datamunge_stats_RectangleWindow_area(window);
  const double rmax = max_of(r, nr);
  for (size_t k = 0; k < nr; ++k) out[k] = 0.0;
  if (correction == DATAMUNGE_STATS_EDGE_BORDER) {
    double* b = (double*)alloc_n(n, sizeof(double));
    if (!b) return no_memory();
    for (size_t i = 0; i < n; ++i) b[i] = boundary_distance(window, PT(points, i, 0), PT(points, i, 1));
    for (size_t k = 0; k < nr; ++k) {
      double num = 0, centres = 0;
      for (size_t i = 0; i < n; ++i) {
        if (b[i] < r[k]) continue;
        ++centres;
        for (size_t j = 0; j < n; ++j)
          if (j != i && hypot(PT(points, i, 0) - PT(points, j, 0), PT(points, i, 1) - PT(points, j, 1)) <= r[k]) ++num;
      }
      out[k] = centres == 0 ? NAN : num / (nd / area * centres);
    }
    datamunge_free(b);
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      const double d = hypot(PT(points, i, 0) - PT(points, j, 0), PT(points, i, 1) - PT(points, j, 1));
      if (d > rmax) continue;
      const double e = pair_weight(points, window, i, j, d, correction);
      for (size_t k = 0; k < nr; ++k)
        if (d <= r[k]) out[k] += e;
    }
  for (size_t k = 0; k < nr; ++k) out[k] *= area / (nd * (nd - 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_besag_l(datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
                                         const double* r, size_t nr, datamunge_stats_EdgeCorrection correction,
                                         double* out) {
  DATAMUNGE_TRY(datamunge_stats_ripley_k(points, window, r, nr, correction, out));
  for (size_t k = 0; k < nr; ++k) out[k] = sqrt(out[k] / PI);
  return DATAMUNGE_OK;
}

datamunge_stats_PairCorrelationOptions datamunge_stats_PairCorrelationOptions_default(void) {
  datamunge_stats_PairCorrelationOptions o;
  o.correction = DATAMUNGE_STATS_EDGE_TRANSLATION;
  o.bandwidth = NAN;
  o.stoyan = 0.15;
  o.divide_by_distance = 0;
  return o;
}

datamunge_status datamunge_stats_pair_correlation(datamunge_cmat_f64 points,
                                                  const datamunge_stats_RectangleWindow* window, const double* r,
                                                  size_t nr, const datamunge_stats_PairCorrelationOptions* options,
                                                  double* out) {
  DATAMUNGE_TRY(validate(points, window, r, nr));
  if (options->correction == DATAMUNGE_STATS_EDGE_BORDER)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pair_correlation: the border correction is not supported");
  const size_t n = points.rows;
  const double nd = (double)n, area = datamunge_stats_RectangleWindow_area(window);
  const double h = isnan(options->bandwidth) ? options->stoyan / sqrt(5 * nd / area) : options->bandwidth;
  if (!(h > 0) || !isfinite(h))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pair_correlation: the bandwidth must be positive");
  const double half = sqrt(5.0) * h;
  const double rmax = max_of(r, nr);
  for (size_t k = 0; k < nr; ++k) out[k] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      const double d = hypot(PT(points, i, 0) - PT(points, j, 0), PT(points, i, 1) - PT(points, j, 1));
      if (d >= rmax + half) continue;
      const double e = pair_weight(points, window, i, j, d, options->correction);
      for (size_t k = 0; k < nr; ++k) {
        const double u = (r[k] - d) / half;
        if (fabs(u) >= 1) continue;
        const double kern = 0.75 / half * (1 - u * u);
        out[k] += kern * e / (options->divide_by_distance ? 2 * PI * d : 1.0);
      }
    }
  for (size_t k = 0; k < nr; ++k) {
    out[k] *= area / (nd * (nd - 1));
    if (!options->divide_by_distance) out[k] = r[k] > 0 ? out[k] / (2 * PI * r[k]) : NAN;
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_QuadratureScheme_clear(datamunge_stats_QuadratureScheme* q) {
  if (!q) return;
  datamunge_free(q->points);
  datamunge_free(q->weights);
  memset(q, 0, sizeof *q);
}

static size_t tile(const datamunge_stats_QuadratureScheme* q, const datamunge_stats_RectangleWindow* w, size_t row,
                   size_t nx, size_t ny, double dx, double dy) {
  const size_t ta = (size_t)((q->points[2 * row] - w->xmin) / dx);
  const size_t tb = (size_t)((q->points[2 * row + 1] - w->ymin) / dy);
  const size_t a = ta < nx - 1 ? ta : nx - 1;
  const size_t b = tb < ny - 1 ? tb : ny - 1;
  return b * nx + a;
}

datamunge_status datamunge_stats_berman_turner_quadrature(datamunge_cmat_f64 points,
                                                          const datamunge_stats_RectangleWindow* window, size_t nx,
                                                          size_t ny, datamunge_stats_QuadratureScheme* q) {
  memset(q, 0, sizeof *q);
  if (!window_ok(window))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "berman_turner_quadrature: the window must have positive finite area");
  if (points.cols != 2 && points.rows > 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "berman_turner_quadrature: points must be n-by-2");
  const size_t n = points.rows;
  for (size_t i = 0; i < n; ++i)
    if (!inside(window, PT(points, i, 0), PT(points, i, 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "berman_turner_quadrature: all points must lie inside the window");
  if ((nx == 0) != (ny == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "berman_turner_quadrature: set both grid sizes or neither");
  if (nx == 0) {
    const size_t rule = (size_t)(10 * ceil(2 * sqrt((double)n) / 10));
    nx = ny = 32 < rule ? rule : 32;
  }
  const double dx = (window->xmax - window->xmin) / (double)nx;
  const double dy = (window->ymax - window->ymin) / (double)ny;
  if (nx > SIZE_MAX / ny || nx * ny > SIZE_MAX - n - 4) return no_memory();
  const size_t m = n + nx * ny + 4;
  q->points = (double*)alloc_n(m, 2 * sizeof(double));
  q->weights = (double*)alloc_n(m, sizeof(double));
  size_t* count = (size_t*)alloc_n(nx * ny, sizeof(size_t));
  if (!q->points || !q->weights || !count) {
    datamunge_free(count);
    datamunge_stats_QuadratureScheme_clear(q);
    return no_memory();
  }
  q->rows = m;
  q->data_points = n;
  size_t row = 0;
  for (size_t i = 0; i < n; ++i, ++row) q->points[2 * row] = PT(points, i, 0), q->points[2 * row + 1] = PT(points, i, 1);
  for (size_t b = 0; b < ny; ++b)
    for (size_t a = 0; a < nx; ++a, ++row) {
      q->points[2 * row] = window->xmin + ((double)a + 0.5) * dx;
      q->points[2 * row + 1] = window->ymin + ((double)b + 0.5) * dy;
    }
  const double cys[2] = {window->ymin, window->ymax}, cxs[2] = {window->xmin, window->xmax};
  for (int b = 0; b < 2; ++b)
    for (int a = 0; a < 2; ++a) {
      q->points[2 * row] = cxs[a];
      q->points[2 * row + 1] = cys[b];
      ++row;
    }
  for (size_t r = 0; r < m; ++r) ++count[tile(q, window, r, nx, ny, dx, dy)];
  for (size_t r = 0; r < m; ++r) q->weights[r] = dx * dy / (double)count[tile(q, window, r, nx, ny, dx, dy)];
  datamunge_free(count);
  return DATAMUNGE_OK;
}

datamunge_stats_PoissonProcessOptions datamunge_stats_PoissonProcessOptions_default(void) {
  datamunge_stats_PoissonProcessOptions o;
  o.grid_x = 0;
  o.grid_y = 0;
  o.max_iterations = 100;
  o.tolerance = 1e-10;
  return o;
}

void datamunge_stats_PoissonProcessFit_clear(datamunge_stats_PoissonProcessFit* f) {
  if (!f) return;
  datamunge_free(f->coefficients);
  datamunge_free(f->standard_errors);
  datamunge_free(f->covariance);
  memset(f, 0, sizeof *f);
}

/* Shared state of the Poisson fit. */
typedef struct {
  const double* z; /* m x p */
  const double* weights;
  const double* data_sum;
  size_t m, p;
} Poisson;

static double eta(const Poisson* ps, const double* b, size_t r) {
  double s = 0;
  for (size_t k = 0; k < ps->p; ++k) s += b[k] * ps->z[r * ps->p + k];
  return s;
}

static double loglik(const Poisson* ps, const double* b) {
  double l = 0;
  for (size_t k = 0; k < ps->p; ++k) l += b[k] * ps->data_sum[k];
  for (size_t r = 0; r < ps->m; ++r) l -= ps->weights[r] * exp(eta(ps, b, r));
  return l;
}

/* Fisher information into info (p x p, zeroed here) and, when grad is not NULL, the score. */
static void information(const Poisson* ps, const double* b, double* info, double* grad) {
  const size_t p = ps->p;
  for (size_t k = 0; k < p * p; ++k) info[k] = 0.0;
  if (grad) memcpy(grad, ps->data_sum, p * sizeof(double));
  for (size_t r = 0; r < ps->m; ++r) {
    const double wl = ps->weights[r] * exp(eta(ps, b, r));
    const double* zr = ps->z + r * p;
    for (size_t a = 0; a < p; ++a) {
      if (grad) grad[a] -= wl * zr[a];
      for (size_t c = 0; c <= a; ++c) info[a * p + c] += wl * zr[a] * zr[c];
    }
  }
  for (size_t a = 0; a < p; ++a)
    for (size_t c = 0; c < a; ++c) info[c * p + a] = info[a * p + c];
}

datamunge_status datamunge_stats_poisson_process_regression(datamunge_cmat_f64 points,
                                                            const datamunge_stats_RectangleWindow* window,
                                                            datamunge_stats_PointCovariatesFn covariates, void* user,
                                                            const datamunge_stats_PoissonProcessOptions* options,
                                                            datamunge_stats_PoissonProcessFit* fit) {
  memset(fit, 0, sizeof *fit);
  if (points.rows == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "poisson_process_regression: need at least one point");
  datamunge_stats_QuadratureScheme q;
  DATAMUNGE_TRY(datamunge_stats_berman_turner_quadrature(points, window, options->grid_x, options->grid_y, &q));
  const size_t m = q.rows, n = q.data_points;
  datamunge_status st = DATAMUNGE_OK;
  double *z = NULL, *data_sum = NULL, *beta = NULL, *trial = NULL, *grad = NULL, *step = NULL, *info = NULL,
         *l = NULL, *e = NULL, *col = NULL;
  size_t p = 0;
  for (size_t r = 0; r < m; ++r) {
    const double* values = NULL;
    size_t size = 0;
    st = covariates(user, q.points[2 * r], q.points[2 * r + 1], &values, &size);
    if (st != DATAMUNGE_OK) goto done;
    if (r == 0) {
      p = size;
      if (p != 0) {
        z = (double*)alloc_n(m, p * sizeof(double));
        if (!z) {
          st = no_memory();
          goto done;
        }
      }
    }
    int ok = size != 0 && size == p;
    for (size_t k = 0; ok && k < size; ++k) ok = isfinite(values[k]);
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "poisson_process_regression: covariate rows must be finite and equal length");
      goto done;
    }
    memcpy(z + r * p, values, p * sizeof(double));
  }
  data_sum = (double*)alloc_n(p, sizeof(double));
  beta = (double*)alloc_n(p, sizeof(double));
  trial = (double*)alloc_n(p, sizeof(double));
  grad = (double*)alloc_n(p, sizeof(double));
  step = (double*)alloc_n(p, sizeof(double));
  info = (double*)alloc_n(p, p * sizeof(double));
  l = (double*)alloc_n(p, p * sizeof(double));
  e = (double*)alloc_n(p, sizeof(double));
  col = (double*)alloc_n(p, sizeof(double));
  fit->coefficients = (double*)alloc_n(p, sizeof(double));
  fit->standard_errors = (double*)alloc_n(p, sizeof(double));
  fit->covariance = (double*)alloc_n(p, p * sizeof(double));
  if (!data_sum || !beta || !trial || !grad || !step || !info || !l || !e || !col || !fit->coefficients ||
      !fit->standard_errors || !fit->covariance) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < n; ++r)
    for (size_t k = 0; k < p; ++k) data_sum[k] += z[r * p + k];
  Poisson ps = {z, q.weights, data_sum, m, p};
  double current = loglik(&ps, beta);
  int ok = 0;
  for (size_t it = 0; it < options->max_iterations; ++it) {
    information(&ps, beta, info, grad);
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, p, p), datamunge_mat_f64_of(l, p, p), &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "poisson_process_regression: the Fisher information is singular");
      goto done;
    }
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, p, p), ok,
                                                          datamunge_cvec_f64_of(grad, p), datamunge_vec_f64_of(step, p));
    if (st != DATAMUNGE_OK) goto done;
    double scale = 1, next = current;
    for (int halve = 0; halve < 60; ++halve, scale /= 2) {
      for (size_t k = 0; k < p; ++k) trial[k] = beta[k] + scale * step[k];
      next = loglik(&ps, trial);
      if (isfinite(next) && next >= current - 1e-12 * fabs(current)) break;
    }
    memcpy(beta, trial, p * sizeof(double));
    fit->iterations = it + 1;
    const double change = fabs(next - current);
    current = next;
    if (change <= options->tolerance * (1 + fabs(current))) {
      fit->converged = 1;
      break;
    }
  }
  fit->p = p;
  memcpy(fit->coefficients, beta, p * sizeof(double));
  fit->log_likelihood = current;
  fit->aic = -2 * current + 2 * (double)p;
  information(&ps, beta, info, NULL);
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, p, p), datamunge_mat_f64_of(l, p, p), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "poisson_process_regression: the Fisher information is singular");
    goto done;
  }
  for (size_t c = 0; c < p; ++c) {
    e[c] = 1;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(l, p, p), ok,
                                                          datamunge_cvec_f64_of(e, p), datamunge_vec_f64_of(col, p));
    if (st != DATAMUNGE_OK) goto done;
    e[c] = 0;
    for (size_t a = 0; a < p; ++a) fit->covariance[a * p + c] = col[a];
  }
  for (size_t k = 0; k < p; ++k) fit->standard_errors[k] = sqrt(fit->covariance[k * p + k]);
  for (size_t r = 0; r < m; ++r) fit->expected_count += q.weights[r] * exp(eta(&ps, beta, r));
done:
  datamunge_stats_QuadratureScheme_clear(&q);
  datamunge_free(z);
  datamunge_free(data_sum);
  datamunge_free(beta);
  datamunge_free(trial);
  datamunge_free(grad);
  datamunge_free(step);
  datamunge_free(info);
  datamunge_free(l);
  datamunge_free(e);
  datamunge_free(col);
  if (st != DATAMUNGE_OK) datamunge_stats_PoissonProcessFit_clear(fit);
  return st;
}

datamunge_status datamunge_stats_poisson_process_intensity(const double* coefficients, size_t p,
                                                           datamunge_stats_PointCovariatesFn covariates, void* user,
                                                           double x, double y, double* out) {
  const double* z = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(covariates(user, x, y, &z, &size));
  if (size != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "poisson_process_intensity: covariate row length does not match the fit");
  double s = 0;
  for (size_t k = 0; k < size; ++k) s += coefficients[k] * z[k];
  *out = exp(s);
  return DATAMUNGE_OK;
}

static void reduced_sample(const double* d, const double* b, size_t count, const double* r, size_t nr, double* out) {
  for (size_t k = 0; k < nr; ++k) {
    const double v = r[k];
    size_t risk = 0, hit = 0;
    for (size_t i = 0; i < count; ++i)
      if (b[i] >= v) ++risk, hit += d[i] <= v;
    out[k] = risk ? (double)hit / (double)risk : NAN;
  }
}

static double nearest(datamunge_cmat_f64 p, double x, double y, size_t skip) {
  double best = INFINITY;
  for (size_t j = 0; j < p.rows; ++j)
    if (j != skip) {
      const double h = hypot(PT(p, j, 0) - x, PT(p, j, 1) - y);
      best = h < best ? h : best;
    }
  return best;
}

datamunge_status datamunge_stats_nearest_neighbour_g(datamunge_cmat_f64 points,
                                                     const datamunge_stats_RectangleWindow* window, const double* r,
                                                     size_t nr, double* out) {
  DATAMUNGE_TRY(validate(points, window, r, nr));
  const size_t n = points.rows;
  double* d = (double*)alloc_n(n, sizeof(double));
  double* b = (double*)alloc_n(n, sizeof(double));
  if (!d || !b) {
    datamunge_free(d);
    datamunge_free(b);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    d[i] = nearest(points, PT(points, i, 0), PT(points, i, 1), i);
    b[i] = boundary_distance(window, PT(points, i, 0), PT(points, i, 1));
  }
  reduced_sample(d, b, n, r, nr, out);
  datamunge_free(d);
  datamunge_free(b);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_empty_space_f(datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
                                               const double* r, size_t nr, size_t grid, double* out) {
  DATAMUNGE_TRY(validate(points, window, r, nr));
  if (grid < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty_space_f: grid must be at least 2");
  if (grid > SIZE_MAX / grid) return no_memory();
  double* d = (double*)alloc_n(grid * grid, sizeof(double));
  double* b = (double*)alloc_n(grid * grid, sizeof(double));
  if (!d || !b) {
    datamunge_free(d);
    datamunge_free(b);
    return no_memory();
  }
  const double dx = (window->xmax - window->xmin) / (double)grid;
  const double dy = (window->ymax - window->ymin) / (double)grid;
  size_t t = 0;
  for (size_t i = 0; i < grid; ++i)
    for (size_t j = 0; j < grid; ++j, ++t) {
      const double x = window->xmin + ((double)i + 0.5) * dx;
      const double y = window->ymin + ((double)j + 0.5) * dy;
      d[t] = nearest(points, x, y, points.rows);
      b[t] = boundary_distance(window, x, y);
    }
  reduced_sample(d, b, grid * grid, r, nr, out);
  datamunge_free(d);
  datamunge_free(b);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_simulate_csr(size_t n, const datamunge_stats_RectangleWindow* window, uint64_t seed,
                                              datamunge_mat_f64 out) {
  if (!window_ok(window))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_csr: the window must have positive finite area");
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, seed);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&rng);
  for (size_t i = 0; i < n; ++i) {
    double u = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(&source, &u));
    PT(out, i, 0) = window->xmin + (window->xmax - window->xmin) * u;
    DATAMUNGE_TRY(datamunge_random_uniform01(&source, &u));
    PT(out, i, 1) = window->ymin + (window->ymax - window->ymin) * u;
  }
  return DATAMUNGE_OK;
}

static datamunge_status summary_values(datamunge_cmat_f64 p, const datamunge_stats_RectangleWindow* w, const double* r,
                                       size_t nr, datamunge_stats_PointPatternSummary s,
                                       datamunge_stats_EdgeCorrection c, double* out) {
  switch (s) {
    case DATAMUNGE_STATS_POINT_SUMMARY_K: return datamunge_stats_ripley_k(p, w, r, nr, c, out);
    case DATAMUNGE_STATS_POINT_SUMMARY_L: return datamunge_stats_besag_l(p, w, r, nr, c, out);
    case DATAMUNGE_STATS_POINT_SUMMARY_G: return datamunge_stats_nearest_neighbour_g(p, w, r, nr, out);
    case DATAMUNGE_STATS_POINT_SUMMARY_F: return datamunge_stats_empty_space_f(p, w, r, nr, 64, out);
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "csr_envelope: unknown summary");
}

datamunge_status datamunge_stats_csr_envelope(datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
                                              const double* r, size_t nr, datamunge_stats_PointPatternSummary summary,
                                              size_t simulations, uint64_t seed,
                                              datamunge_stats_EdgeCorrection correction, double* observed,
                                              double* theoretical, double* lower, double* upper) {
  DATAMUNGE_TRY(validate(points, window, r, nr));
  if (simulations == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "csr_envelope: need at least one simulation");
  DATAMUNGE_TRY(summary_values(points, window, r, nr, summary, correction, observed));
  const size_t n = points.rows;
  const double lambda = (double)n / datamunge_stats_RectangleWindow_area(window);
  for (size_t k = 0; k < nr; ++k) {
    const double v = r[k];
    const double area = PI * v * v;
    theoretical[k] = summary == DATAMUNGE_STATS_POINT_SUMMARY_K   ? area
                     : summary == DATAMUNGE_STATS_POINT_SUMMARY_L ? v
                                                                  : 1 - exp(-lambda * area);
  }
  for (size_t k = 0; k < nr; ++k) lower[k] = INFINITY, upper[k] = -INFINITY;
  double* sim = (double*)alloc_n(n, 2 * sizeof(double));
  double* values = (double*)alloc_n(nr, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!sim || !values) {
    st = no_memory();
    goto done;
  }
  datamunge_random_SplitMix64 seeds;
  datamunge_random_SplitMix64_seed(&seeds, seed);
  for (size_t s = 0; s < simulations; ++s) {
    st = datamunge_stats_simulate_csr(n, window, datamunge_random_SplitMix64_next(&seeds),
                                      datamunge_mat_f64_of(sim, n, 2));
    if (st != DATAMUNGE_OK) goto done;
    st = summary_values(datamunge_cmat_f64_of(sim, n, 2), window, r, nr, summary, correction, values);
    if (st != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < nr; ++k)
      if (isfinite(values[k])) {
        lower[k] = values[k] < lower[k] ? values[k] : lower[k];
        upper[k] = upper[k] < values[k] ? values[k] : upper[k];
      }
  }
  for (size_t k = 0; k < nr; ++k)
    if (!isfinite(lower[k])) lower[k] = upper[k] = NAN;
done:
  datamunge_free(sim);
  datamunge_free(values);
  return st;
}

static double phi(double z) { return 0.5 * erfc(-z / SQRT2); }

datamunge_status datamunge_stats_kernel_intensity(datamunge_cmat_f64 points,
                                                  const datamunge_stats_RectangleWindow* window, const double* x,
                                                  size_t nx, const double* y, size_t ny,
                                                  const datamunge_stats_KernelIntensityOptions* options, double* out) {
  if (!window_ok(window))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_intensity: the window must have positive finite area");
  if (points.rows == 0 || points.cols != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_intensity: need an n-by-2 matrix of points");
  for (size_t i = 0; i < points.rows; ++i)
    if (!inside(window, PT(points, i, 0), PT(points, i, 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_intensity: all points must lie inside the window");
  if (nx == 0 || ny == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_intensity: empty grid");
  double sigma = options->bandwidth;
  if (isnan(options->bandwidth)) {
    const double wx = window->xmax - window->xmin, wy = window->ymax - window->ymin;
    sigma = (wy < wx ? wy : wx) / 8;
  }
  if (!(sigma > 0) || !isfinite(sigma))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_intensity: bandwidth must be positive");
  const double norm = 1 / (2 * PI * sigma * sigma);
  for (size_t i = 0; i < nx; ++i)
    for (size_t j = 0; j < ny; ++j) {
      double s = 0;
      for (size_t k = 0; k < points.rows; ++k) {
        const double dx = x[i] - PT(points, k, 0), dy = y[j] - PT(points, k, 1);
        s += norm * exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
      }
      if (options->edge_correction) {
        const double ex = phi((window->xmax - x[i]) / sigma) - phi((window->xmin - x[i]) / sigma);
        const double ey = phi((window->ymax - y[j]) / sigma) - phi((window->ymin - y[j]) / sigma);
        const double mass = ex * ey;
        s /= mass < 1e-12 ? 1e-12 : mass;
      }
      out[i * ny + j] = s;
    }
  return DATAMUNGE_OK;
}
