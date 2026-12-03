/** @file variance_components.c
 *  @brief Gaussian variance-components models by (restricted) maximum likelihood. All internal
 *         arithmetic is in long double on scaled data, as in the original C++ implementation. */
#include <datamunge/stats/variance_components.h>

#include "likelihood_bfgs.h"
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define VC "variance components: "
#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static const long double PI_L = 3.141592653589793238462643383279502884L;

typedef datamunge_status st_t;

static long double maxl_(long double a, long double b) { return a < b ? b : a; }
static long double minl_(long double a, long double b) { return b < a ? b : a; }

static long double* ld_alloc(size_t count) {
  if (count && count > SIZE_MAX / sizeof(long double)) return NULL;
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static datamunge_cmat_ld cm(const long double* a, size_t r, size_t c) { return datamunge_cmat_ld_of(a, r, c); }
static datamunge_mat_ld mm(long double* a, size_t r, size_t c) { return datamunge_mat_ld_of(a, r, c); }
/** @brief Transposed view of a row-major r x c matrix. */
static datamunge_cmat_ld tm(const long double* a, size_t r, size_t c) {
  datamunge_cmat_ld v = {a, c, r, 1, (ptrdiff_t)c};
  return v;
}
static datamunge_cvec_ld cv(const long double* a, size_t n) { return datamunge_cvec_ld_of(a, n); }
static datamunge_vec_ld vv(long double* a, size_t n) { return datamunge_vec_ld_of(a, n); }

static st_t output(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, VC "result exceeds the finite reporting range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

static long double dot(const long double* a, const long double* b, size_t n) {
  long double s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
  return s;
}

/** @brief out (r x r) = z z^T for z r x c. */
static void kernel(const long double* z, size_t r, size_t c, long double* out) {
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j <= i; ++j) {
      long double value = 0;
      for (size_t k = 0; k < c; ++k) value += z[i * c + k] * z[j * c + k];
      out[i * r + j] = out[j * r + i] = value;
    }
}

static long double log_determinant(const long double* L, size_t n, int ok) {
  if (!ok) return -INFINITY;
  long double result = 0, smallest = INFINITY, largest = 0;
  for (size_t j = 0; j < n; ++j) {
    const long double d = L[j * n + j];
    if (!(d > 0) || !isfinite(d)) return -INFINITY;
    smallest = minl_(smallest, d);
    largest = maxl_(largest, d);
    result += 2 * logl(d);
  }
  return smallest > largest * 8 * sqrtl(LDBL_EPSILON) ? result : -INFINITY;
}

static long double norm_max(const long double* v, size_t n) {
  long double maximum = 0;
  for (size_t i = 0; i < n; ++i) maximum = maxl_(maximum, fabsl(v[i]));
  return maximum;
}

typedef struct Problem {
  size_t n, p, d;
  long double* x;        /* n x p, column-scaled */
  long double* y;        /* n */
  long double** kernels; /* d of n x n */
  int reml;
} Problem;

typedef struct Profile {
  int valid;
  long double value;
  long double* score;           /* d */
  long double* beta;            /* p */
  long double* precision_error; /* n */
  long double* fixed_L;         /* p x p */
  int fixed_ok;
  long double residual;
} Profile;

typedef struct Work {
  long double *shape, *L, *px, *xtpx, *fl, *vn, *vp, *vp2, *fitted, *error, *prec, *ptmp, *prod;
} Work;

static void profile_free(Profile* pr) {
  datamunge_free(pr->score);
  datamunge_free(pr->beta);
  datamunge_free(pr->precision_error);
  datamunge_free(pr->fixed_L);
  memset(pr, 0, sizeof *pr);
}

static st_t profile_alloc(Profile* pr, const Problem* pb) {
  memset(pr, 0, sizeof *pr);
  pr->value = -INFINITY;
  pr->score = ld_alloc(pb->d);
  pr->beta = ld_alloc(pb->p);
  pr->precision_error = ld_alloc(pb->n);
  pr->fixed_L = ld_alloc(pb->p * pb->p);
  if (!pr->score || !pr->beta || !pr->precision_error || !pr->fixed_L) {
    profile_free(pr);
    return datamunge_error(DATAMUNGE_NO_MEMORY, VC "out of memory");
  }
  return DATAMUNGE_OK;
}

static void profile_swap(Profile* a, Profile* b) {
  Profile t = *a;
  *a = *b;
  *b = t;
}

static void work_free(Work* w) {
  long double** f[] = {&w->shape, &w->L,      &w->px,    &w->xtpx, &w->fl,   &w->vn,  &w->vp,
                       &w->vp2,   &w->fitted, &w->error, &w->prec, &w->ptmp, &w->prod};
  for (size_t i = 0; i < sizeof f / sizeof *f; ++i) {
    datamunge_free(*f[i]);
    *f[i] = NULL;
  }
}

static st_t work_alloc(Work* w, size_t n, size_t p) {
  memset(w, 0, sizeof *w);
  w->shape = ld_alloc(n * n);
  w->L = ld_alloc(n * n);
  w->px = ld_alloc(n * p);
  w->xtpx = ld_alloc(p * p);
  w->fl = ld_alloc(p * p);
  w->vn = ld_alloc(n);
  w->vp = ld_alloc(p);
  w->vp2 = ld_alloc(p);
  w->fitted = ld_alloc(n);
  w->error = ld_alloc(n);
  w->prec = ld_alloc(n * n);
  w->ptmp = ld_alloc(p * n);
  w->prod = ld_alloc(n * n);
  if (!w->shape || !w->L || !w->px || !w->xtpx || !w->fl || !w->vn || !w->vp || !w->vp2 || !w->fitted ||
      !w->error || !w->prec || !w->ptmp || !w->prod) {
    work_free(w);
    return datamunge_error(DATAMUNGE_NO_MEMORY, VC "out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Profile likelihood at @p parameters; out->valid is 0 for the empty (failed) profile. */
static st_t evaluate(const Problem* pb, const long double* parameters, Work* w, Profile* out) {
  const size_t n = pb->n, p = pb->p, d = pb->d;
  out->valid = 0;
  out->value = -INFINITY;
  DATAMUNGE_TRY(datamunge_linalg_dense_set_identity_ld(mm(w->shape, n, n)));
  for (size_t k = 0; k < d; ++k) {
    const long double ratio = expm1l(parameters[k]);
    if (!isfinite(ratio)) return DATAMUNGE_OK;
    const long double* K = pb->kernels[k];
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i <= j; ++i) w->shape[j * n + i] += ratio * K[j * n + i];
  }
  int ok = 0, fok = 0;
  memset(w->L, 0, n * n * sizeof(long double));
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(cm(w->shape, n, n), mm(w->L, n, n), &ok));
  const long double log_shape = log_determinant(w->L, n, ok);
  if (!isfinite(log_shape)) return DATAMUNGE_OK;
  const datamunge_cmat_ld L = cm(w->L, n, n);
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(L, ok, cm(pb->x, n, p), mm(w->px, n, p)));
  DATAMUNGE_TRY(datamunge_linalg_dense_matmul_ld(tm(pb->x, n, p), cm(w->px, n, p), mm(w->xtpx, p, p)));
  memset(w->fl, 0, p * p * sizeof(long double));
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(cm(w->xtpx, p, p), mm(w->fl, p, p), &fok));
  const long double log_fixed = log_determinant(w->fl, p, fok);
  if (!isfinite(log_fixed)) return DATAMUNGE_OK;
  const datamunge_cmat_ld FL = cm(w->fl, p, p);
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(L, ok, cv(pb->y, n), vv(w->vn, n)));
  DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(tm(pb->x, n, p), cv(w->vn, n), vv(w->vp, p)));
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(FL, fok, cv(w->vp, p), vv(w->vp2, p)));
  DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(cm(pb->x, n, p), cv(w->vp2, p), vv(w->fitted, n)));
  for (size_t i = 0; i < n; ++i) w->error[i] = pb->y[i] - w->fitted[i];
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_ld(L, ok, cv(w->error, n), vv(w->vn, n)));
  const size_t degrees = pb->reml ? n - p : n;
  const long double residual = dot(w->error, w->vn, n) / (long double)degrees;
  if (!(residual > 0) || !isfinite(residual)) return DATAMUNGE_OK;
  const long double value =
      -.5L * ((long double)degrees * (1 + logl(2 * PI_L * residual)) + log_shape + (pb->reml ? log_fixed : 0)) /
      (long double)n;
  DATAMUNGE_TRY(datamunge_linalg_dense_set_identity_ld(mm(w->prod, n, n)));
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(L, ok, cm(w->prod, n, n), mm(w->prec, n, n)));
  if (pb->reml) {
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(FL, fok, tm(w->px, n, p), mm(w->ptmp, p, n)));
    DATAMUNGE_TRY(datamunge_linalg_dense_matmul_ld(cm(w->px, n, p), cm(w->ptmp, p, n), mm(w->prod, n, n)));
    DATAMUNGE_TRY(datamunge_linalg_dense_sub_ld(cm(w->prec, n, n), cm(w->prod, n, n), mm(w->prec, n, n)));
  }
  int finite = isfinite(value);
  for (size_t j = 0; j < d; ++j) {
    const long double* K = pb->kernels[j];
    DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(cm(K, n, n), cv(w->vn, n), vv(w->fitted, n)));
    const long double explained = dot(w->vn, w->fitted, n) / residual;
    const long double trace = dot(w->prec, K, n * n);
    out->score[j] = .5L * (explained - trace) * expl(parameters[j]) / (long double)n;
  }
  for (size_t j = 0; finite && j < d; ++j) finite = isfinite(out->score[j]);
  if (!finite) return DATAMUNGE_OK;
  out->valid = 1;
  out->value = value;
  memcpy(out->beta, w->vp2, p * sizeof(long double));
  memcpy(out->precision_error, w->vn, n * sizeof(long double));
  memcpy(out->fixed_L, w->fl, p * p * sizeof(long double));
  out->fixed_ok = fok;
  out->residual = residual;
  return DATAMUNGE_OK;
}

static void projected_score(const long double* parameters, const long double* score, size_t d, long double* out) {
  for (size_t j = 0; j < d; ++j) out[j] = (parameters[j] == 0 && score[j] < 0) ? 0 : score[j];
}

typedef struct MaxWork {
  long double *metric, *projected, *direction, *trial, *tproj;
} MaxWork;

/** @brief Maximizes from @p parameters (updated in place) into @p cur; @p next is scratch. */
static st_t maximize(const Problem* pb, long double* parameters, const datamunge_stats_VarianceComponentsOptions* o,
                     Work* w, MaxWork* m, Profile* cur, Profile* next, datamunge_stats_VarianceComponentsStatus* status) {
  const size_t d = pb->d;
  DATAMUNGE_TRY(datamunge_linalg_dense_set_identity_ld(mm(m->metric, d, d)));
  DATAMUNGE_TRY(evaluate(pb, parameters, w, cur));
  if (!cur->valid) {
    *status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_NUMERICAL_FAILURE;
    return DATAMUNGE_OK;
  }
  for (size_t iter = 0;; ++iter) {
    projected_score(parameters, cur->score, d, m->projected);
    const long double pnorm = norm_max(m->projected, d);
    if (pnorm <= o->tolerance) {
      *status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED;
      return DATAMUNGE_OK;
    }
    if (iter == o->max_iterations) {
      *status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_ITERATION_LIMIT;
      return DATAMUNGE_OK;
    }
    int accepted = 0;
    for (int restart = 0; restart < 2 && !accepted; ++restart) {
      if (restart) DATAMUNGE_TRY(datamunge_linalg_dense_set_identity_ld(mm(m->metric, d, d)));
      DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(cm(m->metric, d, d), cv(m->projected, d), vv(m->direction, d)));
      for (size_t j = 0; j < d; ++j)
        if (parameters[j] == 0 && cur->score[j] <= 0) m->direction[j] = 0;
      const long double maximum_step = norm_max(m->direction, d);
      if (!(maximum_step > 0) || !isfinite(maximum_step)) continue;
      long double step = minl_(1.0L, 3 / maximum_step);
      const long double rounding = 64 * LDBL_EPSILON * maxl_(1.0L, fabsl(cur->value));
      for (int attempt = 0; attempt < 72; ++attempt, step *= .5L) {
        long double predicted = 0;
        int same = 1;
        for (size_t j = 0; j < d; ++j) {
          m->trial[j] = maxl_(0.0L, parameters[j] + step * m->direction[j]);
          predicted += cur->score[j] * (m->trial[j] - parameters[j]);
        }
        for (size_t j = 0; same && j < d; ++j) same = m->trial[j] == parameters[j];
        if (same) break;
        if (!(predicted > 0)) continue;
        DATAMUNGE_TRY(evaluate(pb, m->trial, w, next));
        if (!next->valid || next->value - cur->value < 1e-4L * predicted - rounding) continue;
        if (predicted <= rounding) {
          projected_score(m->trial, next->score, d, m->tproj);
          if (norm_max(m->tproj, d) >= pnorm) continue;
        }
        DATAMUNGE_TRY(datamunge_stats_update_likelihood_metric(m->metric, d, d, parameters, m->trial, cur->score,
                                                               next->score, d));
        memcpy(parameters, m->trial, d * sizeof(long double));
        profile_swap(cur, next);
        accepted = 1;
        break;
      }
    }
    if (!accepted) {
      *status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_NUMERICAL_FAILURE;
      return DATAMUNGE_OK;
    }
  }
}

/** @brief Throws (returns INVALID_ARGUMENT) when the covariance blocks are not identifiable. */
static st_t check_identifiable(const Problem* pb, const long double* U, long double* const* random,
                               const size_t* qs) {
  const size_t n = pb->n, p = pb->p, d = pb->d + 1;
  st_t s = DATAMUNGE_OK;
  long double** projected = (long double**)datamunge_calloc(d, sizeof(long double*));
  long double *norm = ld_alloc(d), *gram = ld_alloc(d * d), *gl = ld_alloc(d * d), *a = NULL, *b = NULL;
  if (!projected || !norm || !gram || !gl) goto oom;
  if (pb->reml) {
    if (!(projected[0] = ld_alloc(n * n)) || !(b = ld_alloc(n * n))) goto oom;
    if ((s = datamunge_linalg_dense_matmul_ld(cm(U, n, p), tm(U, n, p), mm(b, n, n))) != DATAMUNGE_OK) goto done;
    if ((s = datamunge_linalg_dense_set_identity_ld(mm(projected[0], n, n))) != DATAMUNGE_OK) goto done;
    if ((s = datamunge_linalg_dense_sub_ld(cm(projected[0], n, n), cm(b, n, n), mm(projected[0], n, n))) !=
        DATAMUNGE_OK)
      goto done;
    for (size_t k = 0; k + 1 < d; ++k) {
      const size_t q = qs[k];
      datamunge_free(a);
      datamunge_free(b);
      a = ld_alloc(p * q);
      b = ld_alloc(n * q);
      if (!a || !b || !(projected[k + 1] = ld_alloc(n * n))) goto oom;
      if ((s = datamunge_linalg_dense_matmul_ld(tm(U, n, p), cm(random[k], n, q), mm(a, p, q))) != DATAMUNGE_OK)
        goto done;
      if ((s = datamunge_linalg_dense_matmul_ld(cm(U, n, p), cm(a, p, q), mm(b, n, q))) != DATAMUNGE_OK) goto done;
      if ((s = datamunge_linalg_dense_sub_ld(cm(random[k], n, q), cm(b, n, q), mm(b, n, q))) != DATAMUNGE_OK)
        goto done;
      kernel(b, n, q, projected[k + 1]);
    }
  } else {
    if (!(projected[0] = ld_alloc(n * n))) goto oom;
    if ((s = datamunge_linalg_dense_set_identity_ld(mm(projected[0], n, n))) != DATAMUNGE_OK) goto done;
  }
  for (size_t i = 0; i < d; ++i) {
    const long double* ai = pb->reml || i == 0 ? projected[i] : pb->kernels[i - 1];
    norm[i] = sqrtl(dot(ai, ai, n * n));
    if (!(norm[i] > 1e-12L * sqrtl((long double)n))) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "a block has no identifiable variance");
      goto done;
    }
    gram[i * d + i] = 1;
    for (size_t j = 0; j < i; ++j) {
      const long double* aj = pb->reml || j == 0 ? projected[j] : pb->kernels[j - 1];
      gram[i * d + j] = dot(ai, aj, n * n) / norm[i] / norm[j];
    }
  }
  {
    int ok = 0;
    if ((s = datamunge_linalg_cholesky_ld(cm(gram, d, d), mm(gl, d, d), &ok)) != DATAMUNGE_OK) goto done;
    if (!isfinite(log_determinant(gl, d, ok)))
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "dependent covariance blocks");
  }
  goto done;
oom:
  s = datamunge_error(DATAMUNGE_NO_MEMORY, VC "out of memory");
done:
  if (projected)
    for (size_t i = 0; i < d; ++i) datamunge_free(projected[i]);
  datamunge_free(projected);
  datamunge_free(norm);
  datamunge_free(gram);
  datamunge_free(gl);
  datamunge_free(a);
  datamunge_free(b);
  return s;
}

datamunge_stats_VarianceComponentsOptions datamunge_stats_VarianceComponentsOptions_default(void) {
  datamunge_stats_VarianceComponentsOptions o = {1, 200, 1e-9};
  return o;
}

void datamunge_stats_VarianceComponentsFit_clear(datamunge_stats_VarianceComponentsFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->covariance);
  datamunge_free(fit->variances);
  if (fit->effects)
    for (size_t b = 0; b < fit->blocks; ++b) datamunge_free(fit->effects[b]);
  datamunge_free(fit->effects);
  datamunge_free(fit->effect_counts);
  datamunge_free(fit->fitted);
  memset(fit, 0, sizeof *fit);
}

static int all_finite(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

datamunge_status datamunge_stats_variance_components_predict(const double* coefficients, size_t p,
                                                             const double* const* effects, const size_t* effect_counts,
                                                             size_t blocks, datamunge_cmat_f64 fixed_design,
                                                             const datamunge_cmat_f64* random_designs,
                                                             size_t random_count, double* out) {
  const size_t n = fixed_design.rows;
  int finite = fixed_design.cols == p && all_finite(fixed_design);
  for (size_t j = 0; finite && j < p; ++j) finite = isfinite(coefficients[j]);
  if (!finite || (random_count != 0 && random_count != blocks))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "incompatible prediction design");
  for (size_t b = 0; b < random_count; ++b) {
    int good = random_designs[b].rows == n && random_designs[b].cols == effect_counts[b] &&
               all_finite(random_designs[b]);
    for (size_t j = 0; good && j < effect_counts[b]; ++j) good = isfinite(effects[b][j]);
    if (!good) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "incompatible random prediction design");
  }
  for (size_t i = 0; i < n; ++i) {
    long double value = 0;
    for (size_t j = 0; j < p; ++j) value += (long double)AT(fixed_design, i, j) * coefficients[j];
    for (size_t b = 0; b < random_count; ++b)
      for (size_t j = 0; j < effect_counts[b]; ++j) value += (long double)AT(random_designs[b], i, j) * effects[b][j];
    DATAMUNGE_TRY(output(value, &out[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_variance_components(datamunge_cmat_f64 fixed_design, const double* response,
                                                         size_t response_size, const datamunge_cmat_f64* random_designs,
                                                         size_t random_count,
                                                         const datamunge_stats_VarianceComponentsOptions* options,
                                                         datamunge_stats_VarianceComponentsFit* out) {
  const datamunge_stats_VarianceComponentsOptions o =
      options ? *options : datamunge_stats_VarianceComponentsOptions_default();
  const size_t n = fixed_design.rows, p = fixed_design.cols;
  int finite = all_finite(fixed_design);
  for (size_t i = 0; finite && i < response_size; ++i) finite = isfinite(response[i]);
  if (n <= p || p == 0 || response_size != n || random_count == 0 || !(o.tolerance > 0 && o.tolerance < 1) ||
      o.max_iterations == 0 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "invalid fixed design, response or controls");
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double);
  const size_t blocks = random_count + 1;
  if (n > capacity / n || blocks > capacity / blocks)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR,
                           VC "dense covariance or information exceeds storage capacity");
  const size_t d = random_count;
  st_t s = DATAMUNGE_OK;
  Problem pb = {n, p, d, NULL, NULL, NULL, o.reml != 0};
  Work w;
  memset(&w, 0, sizeof w);
  MaxWork mw = {0};
  Profile best = {0}, trial = {0}, next = {0};
  long double *x_scale = NULL, *U = NULL, *sv = NULL, *V = NULL, *b0 = NULL, *fit0 = NULL, *z_scale = NULL;
  long double *best_par = NULL, *trial_par = NULL, *cov = NULL, *eff = NULL;
  long double** random = NULL;
  size_t* qs = NULL;
  datamunge_stats_VarianceComponentsFit r;
  memset(&r, 0, sizeof r);
  pb.x = ld_alloc(n * p);
  pb.y = ld_alloc(n);
  x_scale = ld_alloc(p);
  if (!pb.x || !pb.y || !x_scale) goto oom;
  long double y_scale = 0;
  for (size_t i = 0; i < n; ++i) y_scale = maxl_(y_scale, fabsl((long double)response[i]));
  if (y_scale == 0) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "no residual variation");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) pb.y[i] = response[i] / y_scale;
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) x_scale[j] = maxl_(x_scale[j], fabsl((long double)AT(fixed_design, i, j)));
    if (x_scale[j] == 0) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "zero fixed design column");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) pb.x[i * p + j] = AT(fixed_design, i, j) / x_scale[j];
  }
  {
    U = ld_alloc(n * p);
    sv = ld_alloc(p);
    V = ld_alloc(p * p);
    b0 = ld_alloc(p);
    fit0 = ld_alloc(n);
    if (!U || !sv || !V || !b0 || !fit0) goto oom;
    datamunge_linalg_SVDInfo info;
    memset(&info, 0, sizeof info);
    if ((s = datamunge_linalg_svd_ld(cm(pb.x, n, p), 0.0L, 60, mm(U, n, p), sv, mm(V, p, p), &info)) != DATAMUNGE_OK)
      goto done;
    if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(sv, p, n, p, -1) != p) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "aliased fixed design");
      goto done;
    }
    if ((s = datamunge_linalg_SVDDecomposition_solve_ld(cm(U, n, p), sv, cm(V, p, p), -1, cv(pb.y, n),
                                                        vv(b0, p))) != DATAMUNGE_OK)
      goto done;
    if ((s = datamunge_linalg_dense_matvec_ld(cm(pb.x, n, p), cv(b0, p), vv(fit0, n))) != DATAMUNGE_OK) goto done;
    long double error = 0;
    for (size_t i = 0; i < n; ++i) error = maxl_(error, fabsl(pb.y[i] - fit0[i]));
    if (error <= 64 * LDBL_EPSILON) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "no residual variation");
      goto done;
    }
  }
  random = (long double**)datamunge_calloc(d, sizeof(long double*));
  pb.kernels = (long double**)datamunge_calloc(d, sizeof(long double*));
  qs = (size_t*)datamunge_calloc(d, sizeof(size_t));
  z_scale = ld_alloc(d);
  if (!random || !pb.kernels || !qs || !z_scale) goto oom;
  for (size_t b = 0; b < d; ++b) {
    const datamunge_cmat_f64 in = random_designs[b];
    if (in.rows != n || in.cols == 0 || !all_finite(in)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "invalid random design");
      goto done;
    }
    long double rms = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < in.cols; ++j) rms = hypotl(rms, (long double)AT(in, i, j));
    rms /= sqrtl((long double)n);
    if (!(rms > 0) || !isfinite(rms)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, VC "unusable random design scale");
      goto done;
    }
    qs[b] = in.cols;
    if (!(random[b] = ld_alloc(n * in.cols)) || !(pb.kernels[b] = ld_alloc(n * n))) goto oom;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < in.cols; ++j) random[b][i * in.cols + j] = AT(in, i, j) / rms;
    z_scale[b] = rms;
    kernel(random[b], n, in.cols, pb.kernels[b]);
  }
  if ((s = check_identifiable(&pb, U, random, qs)) != DATAMUNGE_OK) goto done;

  if ((s = work_alloc(&w, n, p)) != DATAMUNGE_OK) goto done;
  if ((s = profile_alloc(&best, &pb)) != DATAMUNGE_OK || (s = profile_alloc(&trial, &pb)) != DATAMUNGE_OK ||
      (s = profile_alloc(&next, &pb)) != DATAMUNGE_OK)
    goto done;
  mw.metric = ld_alloc(d * d);
  mw.projected = ld_alloc(d);
  mw.direction = ld_alloc(d);
  mw.trial = ld_alloc(d);
  mw.tproj = ld_alloc(d);
  best_par = ld_alloc(d);
  trial_par = ld_alloc(d);
  if (!mw.metric || !mw.projected || !mw.direction || !mw.trial || !mw.tproj || !best_par || !trial_par) goto oom;
  {
    int have_best = 0;
    datamunge_stats_VarianceComponentsStatus best_status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_NUMERICAL_FAILURE;
    const long double starts[3] = {0.L, logl(2.L), logl(11.L)};
    for (int t = 0; t < 3; ++t) {
      datamunge_stats_VarianceComponentsStatus ts = DATAMUNGE_STATS_VARIANCE_COMPONENTS_NUMERICAL_FAILURE;
      for (size_t j = 0; j < d; ++j) trial_par[j] = starts[t];
      if ((s = maximize(&pb, trial_par, &o, &w, &mw, &trial, &next, &ts)) != DATAMUNGE_OK) goto done;
      const long double tv = trial.valid ? trial.value : -INFINITY, bv = best.valid ? best.value : -INFINITY;
      const long double difference = tv - bv;
      if (difference > 1e-13L || (fabsl(difference) <= 1e-13L && ts == DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED &&
                                  best_status != DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED)) {
        profile_swap(&best, &trial);
        long double* tp = best_par;
        best_par = trial_par;
        trial_par = tp;
        best_status = ts;
        have_best = 1;
      }
    }
    if (!have_best) {
      s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, VC "no usable likelihood fit");
      goto done;
    }
    r.status = best_status;
  }
  {
    const Profile* pr = &best;
    const long double error_variance = pr->residual * y_scale * y_scale;
    long double log_likelihood = (long double)n * pr->value - (long double)(o.reml ? n - p : n) * logl(y_scale);
    if (o.reml)
      for (size_t j = 0; j < p; ++j) log_likelihood -= logl(x_scale[j]);
    r.p = p;
    r.n = n;
    r.blocks = d;
    r.reml = o.reml != 0;
    r.coefficients = (double*)datamunge_calloc(p, sizeof(double));
    r.covariance = (double*)datamunge_calloc(p * p, sizeof(double));
    r.variances = (double*)datamunge_calloc(d, sizeof(double));
    r.effect_counts = (size_t*)datamunge_calloc(d, sizeof(size_t));
    r.effects = (double**)datamunge_calloc(d, sizeof(double*));
    r.fitted = (double*)datamunge_calloc(n, sizeof(double));
    cov = ld_alloc(p * p);
    if (!r.coefficients || !r.covariance || !r.variances || !r.effect_counts || !r.effects || !r.fitted || !cov)
      goto oom;
    if ((s = output(error_variance, &r.residual_variance)) != DATAMUNGE_OK) goto done;
    if ((s = output(log_likelihood, &r.log_likelihood)) != DATAMUNGE_OK) goto done;
    if (!(r.residual_variance > 0)) {
      s = datamunge_error(DATAMUNGE_OVERFLOW, VC "residual variance rounds to zero");
      goto done;
    }
    for (size_t j = 0; j < p; ++j)
      if ((s = output(pr->beta[j] * (y_scale / x_scale[j]), &r.coefficients[j])) != DATAMUNGE_OK) goto done;
    if ((s = datamunge_linalg_dense_set_identity_ld(mm(w.fl, p, p))) != DATAMUNGE_OK) goto done;
    if ((s = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(cm(pr->fixed_L, p, p), pr->fixed_ok,
                                                                    cm(w.fl, p, p), mm(cov, p, p))) != DATAMUNGE_OK)
      goto done;
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j <= i; ++j) {
        double v = 0;
        if ((s = output(cov[i * p + j] * pr->residual * (y_scale / x_scale[i]) * (y_scale / x_scale[j]), &v)) !=
            DATAMUNGE_OK)
          goto done;
        r.covariance[i * p + j] = r.covariance[j * p + i] = v;
      }
    for (size_t b = 0; b < d; ++b) {
      const long double ratio = expm1l(best_par[b]);
      const long double scale = y_scale / z_scale[b];
      if ((s = output(pr->residual * ratio * scale * scale, &r.variances[b])) != DATAMUNGE_OK) goto done;
      const size_t q = qs[b];
      datamunge_free(eff);
      eff = ld_alloc(q);
      r.effects[b] = (double*)datamunge_calloc(q, sizeof(double));
      if (!eff || !r.effects[b]) goto oom;
      r.effect_counts[b] = q;
      if ((s = datamunge_linalg_dense_matvec_ld(tm(random[b], n, q), cv(pr->precision_error, n), vv(eff, q))) !=
          DATAMUNGE_OK)
        goto done;
      for (size_t j = 0; j < q; ++j)
        if ((s = output(ratio * scale * eff[j], &r.effects[b][j])) != DATAMUNGE_OK) goto done;
      if (ratio == 0 && r.status == DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED)
        r.status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_BOUNDARY;
    }
    if ((s = datamunge_stats_variance_components_predict(r.coefficients, p, (const double* const*)r.effects,
                                                         r.effect_counts, d, fixed_design, random_designs, d,
                                                         r.fitted)) != DATAMUNGE_OK)
      goto done;
  }
  *out = r;
  memset(&r, 0, sizeof r);
  goto done;
oom:
  s = datamunge_error(DATAMUNGE_NO_MEMORY, VC "out of memory");
done:
  datamunge_stats_VarianceComponentsFit_clear(&r);
  if (random)
    for (size_t b = 0; b < d; ++b) datamunge_free(random[b]);
  if (pb.kernels)
    for (size_t b = 0; b < d; ++b) datamunge_free(pb.kernels[b]);
  datamunge_free(random);
  datamunge_free(pb.kernels);
  datamunge_free(pb.x);
  datamunge_free(pb.y);
  datamunge_free(qs);
  datamunge_free(x_scale);
  datamunge_free(z_scale);
  datamunge_free(U);
  datamunge_free(sv);
  datamunge_free(V);
  datamunge_free(b0);
  datamunge_free(fit0);
  datamunge_free(cov);
  datamunge_free(eff);
  datamunge_free(best_par);
  datamunge_free(trial_par);
  datamunge_free(mw.metric);
  datamunge_free(mw.projected);
  datamunge_free(mw.direction);
  datamunge_free(mw.trial);
  datamunge_free(mw.tproj);
  profile_free(&best);
  profile_free(&trial);
  profile_free(&next);
  work_free(&w);
  return s;
}
