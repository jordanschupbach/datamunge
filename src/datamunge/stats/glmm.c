/** @file glmm.c
 *  @brief PQL generalized linear mixed models: working-response relinearization, the Gaussian
 *         working criterion through per-group Woodbury solves, the bounded theta search and the
 *         estimates, plus the random-intercept simulator.
 *
 *  Literal port of the former C++ implementation (same loop and accumulation order, same dense
 *  Cholesky kernels). Every criterion evaluation of a fit reuses one workspace.
 */

#include <datamunge/stats/glmm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/differential_evolution.h>
#include <datamunge/optim/nelder_mead.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/detail/mixed_model_formula.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief 2 pi, for the Gaussian working normalization. */
static const double kTwoPi = 6.283185307179586476925286766559;
/** @brief Lower working-mean guard, also the binomial distance from one. */
static const double kMuEps = 1e-8;

/** @brief Element (i, j) of a strided read-only matrix view. */
#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/* ------------------------------------------------------------------ link arithmetic */

double datamunge_stats_glmm_inverse_link(datamunge_stats_GLMMFamily family, double eta) {
  switch (family) {
  case DATAMUNGE_STATS_GLMM_BINOMIAL: {
    const double e = exp(-fabs(eta));
    return eta >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
  }
  case DATAMUNGE_STATS_GLMM_POISSON:
    return exp(eta);
  }
  return 0.0;
}

/** @brief d eta / d mu at a guarded mean. */
static double link_derivative(datamunge_stats_GLMMFamily family, double mu) {
  switch (family) {
  case DATAMUNGE_STATS_GLMM_BINOMIAL:
    return 1.0 / (mu * (1.0 - mu));
  case DATAMUNGE_STATS_GLMM_POISSON:
    return 1.0 / mu;
  }
  return 0.0;
}

/** @brief Conditional variance function (dispersion one). */
static double variance_function(datamunge_stats_GLMMFamily family, double mu) {
  switch (family) {
  case DATAMUNGE_STATS_GLMM_BINOMIAL:
    return mu * (1.0 - mu);
  case DATAMUNGE_STATS_GLMM_POISSON:
    return mu;
  }
  return 0.0;
}

/** @brief Guards a finite working mean away from zero precision (std::min/std::max order). */
static datamunge_status clamp_mu(datamunge_stats_GLMMFamily family, double mu, double* out) {
  if (!isfinite(mu)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: working response mean is nonfinite");
  const double lo = kMuEps < mu ? mu : kMuEps;
  if (family == DATAMUNGE_STATS_GLMM_BINOMIAL) {
    const double hi = 1.0 - kMuEps;
    *out = lo < hi ? lo : hi;
  } else {
    *out = lo;
  }
  return DATAMUNGE_OK;
}

/** @brief One row of the working model: guarded mean, working response and precision at @p eta. */
static datamunge_status working_row(datamunge_stats_GLMMFamily family, double eta, double y, double* mu, double* z,
                                    double* w) {
  DATAMUNGE_TRY(clamp_mu(family, datamunge_stats_glmm_inverse_link(family, eta), mu));
  const double gprime = link_derivative(family, *mu);
  *z = eta + (y - *mu) * gprime;
  *w = 1.0 / (gprime * gprime * variance_function(family, *mu));
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ validation */

datamunge_stats_GLMMOptions datamunge_stats_GLMMOptions_default(void) {
  datamunge_stats_GLMMOptions o;
  o.family = DATAMUNGE_STATS_GLMM_BINOMIAL;
  o.max_iterations = 20;
  o.tol = 1e-6;
  o.de_population_size = 30;
  o.de_max_generations = 150;
  o.theta_bound = 5.0;
  o.seed = 42;
  o.has_fixed_random_intercept_sd = 0;
  o.fixed_random_intercept_sd = 0.0;
  return o;
}

datamunge_status datamunge_stats_glmm_check_options(const datamunge_stats_GLMMOptions* o) {
  if (o->family != DATAMUNGE_STATS_GLMM_BINOMIAL && o->family != DATAMUNGE_STATS_GLMM_POISSON)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: unsupported family");
  if (o->max_iterations == 0 || !(o->tol > 0.0) || !isfinite(o->tol) || !(o->theta_bound > 0.0) ||
      !isfinite(o->theta_bound))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: invalid outer iteration, tolerance or covariance bound");
  if (o->has_fixed_random_intercept_sd) {
    if (o->fixed_random_intercept_sd < 0 || !isfinite(o->fixed_random_intercept_sd))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: known random-intercept SD must be finite and nonnegative");
  } else if (o->de_population_size < 4 || o->de_max_generations == 0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "GLMM: DE requires at least four candidates and positive generations");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glmm_validate_response(datamunge_stats_GLMMFamily family, const double* y, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const double v = y[i];
    if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: response must be finite");
    if (family == DATAMUNGE_STATS_GLMM_BINOMIAL && v != 0.0 && v != 1.0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: binomial response must be exactly zero or one");
    if (family == DATAMUNGE_STATS_GLMM_POISSON && (v < 0.0 || v != floor(v)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: Poisson response must be a nonnegative integer");
  }
  return DATAMUNGE_OK;
}

/** @brief a * b into @p out, or 0 on size_t overflow. */
static int mul_ok(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > SIZE_MAX / a) return 0;
  *out = a * b;
  return 1;
}

/** @brief *total += part, or 0 on overflow. */
static int add_ok(size_t* total, size_t part) {
  if (part > SIZE_MAX - *total) return 0;
  *total += part;
  return 1;
}

/** @brief The LENGTH_ERROR of oversized inputs. */
static datamunge_status too_large(void) { return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GLMM: dimensions too large"); }

/** @brief The NO_MEMORY error. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "GLMM: out of memory"); }

/** @brief Allocates @p count doubles (zeroed, plus one spare so the size is never zero), or NULL. */
static double* alloc_doubles(size_t count) {
  if (count > SIZE_MAX / sizeof(double) - 1) return NULL;
  return (double*)datamunge_calloc(count + 1, sizeof(double));
}

/** @brief Shape checks shared by every entry point that reads the designs. */
static datamunge_status check_shape(const datamunge_stats_GLMMData* data) {
  const size_t n = data->x.rows;
  if (data->z.rows != n || (n > 0 && (data->y == NULL || data->group_index == NULL)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "GLMM: response, design, random-effect design and group sizes must agree");
  if (data->z.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: random-effects term has no terms (no intercept, no slopes)");
  for (size_t i = 0; i < n; ++i)
    if (data->group_index[i] >= data->num_groups)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: group index out of range");
  return DATAMUNGE_OK;
}

/** @brief Everything the fit requires of @p data beyond its shape. */
static datamunge_status check_fit_data(const datamunge_stats_GLMMData* data, const datamunge_stats_GLMMOptions* o) {
  DATAMUNGE_TRY(check_shape(data));
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  if (data->num_groups < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: grouping factor must have at least 2 distinct levels");
  if (p == 0 || n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: not enough complete observations to fit the fixed effects");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(CM(data->x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: fixed design must be finite");
  DATAMUNGE_TRY(datamunge_stats_glmm_validate_response(data->family, data->y, n));
  if (o->has_fixed_random_intercept_sd && data->z.cols != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: a known intercept SD requires random-intercept-only structure");
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < data->z.cols; ++k)
      if (!isfinite(CM(data->z, i, k)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: random slopes must be finite");
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ groups and workspace */

/** @brief Rows of each group in compressed form (ascending within a group). */
typedef struct GroupRows {
  size_t* offsets; /**< num_groups + 1 offsets into rows. */
  size_t* rows;    /**< n row indices. */
  size_t max_size; /**< Largest group. */
} GroupRows;

/** @brief Releases @p gr. */
static void group_rows_free(GroupRows* gr) {
  datamunge_free(gr->offsets);
  datamunge_free(gr->rows);
  gr->offsets = NULL;
  gr->rows = NULL;
}

/** @brief Builds the compressed group rows (a counting sort keeps rows ascending). */
static datamunge_status group_rows_build(const datamunge_stats_GLMMData* data, GroupRows* gr) {
  const size_t n = data->x.rows;
  const size_t groups = data->num_groups;
  gr->max_size = 0;
  if (groups > SIZE_MAX / sizeof(size_t) - 1 || n > SIZE_MAX / sizeof(size_t) - 1) return too_large();
  gr->offsets = (size_t*)datamunge_calloc(groups + 1, sizeof(size_t));
  gr->rows = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (gr->offsets == NULL || gr->rows == NULL) {
    group_rows_free(gr);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) ++gr->offsets[data->group_index[i] + 1];
  for (size_t g = 0; g < groups; ++g) {
    if (gr->offsets[g + 1] > gr->max_size) gr->max_size = gr->offsets[g + 1];
    gr->offsets[g + 1] += gr->offsets[g];
  }
  for (size_t i = 0; i < n; ++i) gr->rows[gr->offsets[data->group_index[i]]++] = i;
  for (size_t g = groups; g > 0; --g) gr->offsets[g] = gr->offsets[g - 1];
  gr->offsets[0] = 0;
  return DATAMUNGE_OK;
}

/** @brief Scratch of the working criterion: per-group Woodbury operators and the p-sized system. */
typedef struct Workspace {
  double* lambda;  /**< q x q. */
  double* s;       /**< q x q, I + (Z Lambda)' W (Z Lambda) of the current group. */
  double* factors; /**< num_groups q x q Cholesky factors of S_g. */
  double* zl;      /**< n x q, Z_g Lambda of every group in compressed row order. */
  double* weights; /**< n working precisions in compressed row order. */
  double* xg;      /**< max_ng x p. */
  double* minv_xg; /**< max_ng x p. */
  double* zg;      /**< max_ng. */
  double* minv_zg; /**< max_ng. */
  double* col;     /**< max_ng, one right-hand-side column. */
  double* col_out; /**< max_ng, its solution. */
  double* rhs;     /**< q. */
  double* t;       /**< q. */
  double* xtwx;    /**< p x p. */
  double* lx;      /**< p x p Cholesky factor of xtwx. */
  double* xtwz;    /**< p. */
  double* beta;    /**< p. */
  void* block;     /**< The single allocation. */
} Workspace;

/** @brief Allocates the criterion scratch. */
static datamunge_status workspace_init(Workspace* ws, const GroupRows* gr, size_t n, size_t groups, size_t p, size_t q) {
  const size_t max_ng = gr->max_size;
  size_t qq, gqq, nq, ngp, pp, total = 0;
  if (!mul_ok(q, q, &qq) || !mul_ok(groups, qq, &gqq) || !mul_ok(n, q, &nq) || !mul_ok(max_ng, p, &ngp) ||
      !mul_ok(p, p, &pp))
    return too_large();
  const size_t parts[] = {qq, qq, gqq, nq, n, ngp, ngp, max_ng, max_ng, max_ng, max_ng, q, q, pp, pp, p, p};
  for (size_t i = 0; i < sizeof parts / sizeof parts[0]; ++i)
    if (!add_ok(&total, parts[i])) return too_large();
  double* block = alloc_doubles(total);
  if (block == NULL) return total > SIZE_MAX / sizeof(double) - 1 ? too_large() : no_memory();
  ws->block = block;
  double** slots[] = {&ws->lambda, &ws->s,       &ws->factors, &ws->zl,  &ws->weights, &ws->xg,
                      &ws->minv_xg, &ws->zg,     &ws->minv_zg, &ws->col, &ws->col_out, &ws->rhs,
                      &ws->t,      &ws->xtwx,    &ws->lx,      &ws->xtwz, &ws->beta};
  for (size_t i = 0; i < sizeof slots / sizeof slots[0]; ++i) {
    *slots[i] = block;
    block += parts[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Internal outcome of one criterion evaluation (messages are set only by the callers). */
enum {
  PROFILE_OK = 0,          /**< Evaluated. */
  PROFILE_BAD_WEIGHT = 1,  /**< A working precision is not positive and finite. */
  PROFILE_NOT_PD = 2,      /**< A group's S_g is not positive definite. */
  PROFILE_RANK = 3,        /**< X' M^-1 X is not positive definite. */
  PROFILE_NONFINITE = 4,   /**< The criterion is not finite. */
  PROFILE_KERNEL = 5       /**< A kernel returned an error (its status is passed back). */
};

/** @brief Maps a profile code to a status with the C++ message. */
static datamunge_status profile_status(int code, datamunge_status kernel_status) {
  switch (code) {
  case PROFILE_OK:
    return DATAMUNGE_OK;
  case PROFILE_BAD_WEIGHT:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: invalid working precision");
  case PROFILE_NOT_PD:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: working Woodbury matrix is not positive definite");
  case PROFILE_RANK:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: fixed-effects design is rank-deficient");
  case PROFILE_NONFINITE:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: nonfinite working criterion");
  default:
    return kernel_status;
  }
}

/** @brief Applies M_g^-1 = W - W Z L S^-1 L' Z' W to one strided vector of length n_g
 *         (the former WeightedGroupBlock::solve). */
static datamunge_status block_solve(const Workspace* ws, const GroupRows* gr, size_t g, size_t q, const double* v,
                                    ptrdiff_t v_stride, double* out, ptrdiff_t out_stride) {
  const size_t start = gr->offsets[g];
  const size_t ng = gr->offsets[g + 1] - start;
  const double* zl = ws->zl + start * q;
  const double* w = ws->weights + start;
  for (size_t k = 0; k < q; ++k) ws->rhs[k] = 0.0;
  for (size_t a = 0; a < ng; ++a) {
    const double o = w[a] * v[(ptrdiff_t)a * v_stride];
    out[(ptrdiff_t)a * out_stride] = o;
    for (size_t k = 0; k < q; ++k) ws->rhs[k] += zl[a * q + k] * o;
  }
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(ws->factors + g * q * q, q, q), 1,
                                                                 datamunge_cvec_f64_of(ws->rhs, q),
                                                                 datamunge_vec_f64_of(ws->t, q)));
  for (size_t a = 0; a < ng; ++a) {
    double* o = out + (ptrdiff_t)a * out_stride;
    for (size_t k = 0; k < q; ++k) *o -= w[a] * zl[a * q + k] * ws->t[k];
  }
  return DATAMUNGE_OK;
}

/** @brief The Gaussian working criterion at @p theta for working response @p z and precision
 *         @p w (the former compute_weighted_profile()).
 *
 *  On PROFILE_OK, ws->beta holds the profiled fixed effects, ws->lx the factor of X' M^-1 X, and
 *  ws->zl/weights/factors the Woodbury operator of every group.
 *  @return A PROFILE_* code; *kernel_status is set for PROFILE_KERNEL. */
static int compute_profile(const datamunge_stats_GLMMData* data, const GroupRows* gr, const double* theta,
                           size_t theta_size, const double* z, const double* w, Workspace* ws, double* criterion,
                           datamunge_status* kernel_status) {
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const double* lambda = ws->lambda;
  datamunge_status st = datamunge_stats_detail_build_lambda(theta, theta_size, q, datamunge_mat_f64_of(ws->lambda, q, q));
  if (st != DATAMUNGE_OK) goto kernel_error;

  for (size_t i = 0; i < p * p; ++i) ws->xtwx[i] = 0.0;
  for (size_t j = 0; j < p; ++j) ws->xtwz[j] = 0.0;
  double log_det_sum = 0.0;

  for (size_t g = 0; g < data->num_groups; ++g) {
    const size_t start = gr->offsets[g];
    const size_t* rows = gr->rows + start;
    const size_t ng = gr->offsets[g + 1] - start;
    double* zl = ws->zl + start * q;
    double* weights = ws->weights + start;

    for (size_t a = 0; a < ng; ++a) /* Z_g * Lambda (Lambda lower triangular) */
      for (size_t k = 0; k < q; ++k) {
        double s = 0.0;
        for (size_t c = k; c < q; ++c) s += CM(data->z, rows[a], c) * lambda[c * q + k];
        zl[a * q + k] = s;
      }

    for (size_t j = 0; j < q; ++j)
      for (size_t k = 0; k < q; ++k) ws->s[j * q + k] = (j == k) ? 1.0 : 0.0;
    double log_det = 0.0;
    for (size_t a = 0; a < ng; ++a) {
      weights[a] = w[rows[a]];
      if (!(weights[a] > 0.0) || !isfinite(weights[a])) return PROFILE_BAD_WEIGHT;
      log_det -= log(weights[a]);
      for (size_t j = 0; j < q; ++j)
        for (size_t k = 0; k < q; ++k) ws->s[j * q + k] += weights[a] * zl[a * q + j] * zl[a * q + k];
    }
    double* factor = ws->factors + g * q * q;
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(ws->s, q, q), datamunge_mat_f64_of(factor, q, q), &ok);
    if (st != DATAMUNGE_OK) goto kernel_error;
    if (!ok) return PROFILE_NOT_PD;
    for (size_t k = 0; k < q; ++k) log_det += 2.0 * log(factor[k * q + k]);
    log_det_sum += log_det;

    for (size_t a = 0; a < ng; ++a) {
      for (size_t j = 0; j < p; ++j) ws->xg[a * p + j] = CM(data->x, rows[a], j);
      ws->zg[a] = z[rows[a]];
    }
    for (size_t j = 0; j < p; ++j) { /* column by column, as DenseMatrix solve did */
      for (size_t a = 0; a < ng; ++a) ws->col[a] = ws->xg[a * p + j];
      st = block_solve(ws, gr, g, q, ws->col, 1, ws->col_out, 1);
      if (st != DATAMUNGE_OK) goto kernel_error;
      for (size_t a = 0; a < ng; ++a) ws->minv_xg[a * p + j] = ws->col_out[a];
    }
    st = block_solve(ws, gr, g, q, ws->zg, 1, ws->minv_zg, 1);
    if (st != DATAMUNGE_OK) goto kernel_error;

    for (size_t j1 = 0; j1 < p; ++j1) {
      for (size_t j2 = 0; j2 < p; ++j2) {
        double s = 0.0;
        for (size_t a = 0; a < ng; ++a) s += ws->xg[a * p + j1] * ws->minv_xg[a * p + j2];
        ws->xtwx[j1 * p + j2] += s;
      }
      double sy = 0.0;
      for (size_t a = 0; a < ng; ++a) sy += ws->xg[a * p + j1] * ws->minv_zg[a];
      ws->xtwz[j1] += sy;
    }
  }

  int ok = 0;
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(ws->xtwx, p, p), datamunge_mat_f64_of(ws->lx, p, p), &ok);
  if (st != DATAMUNGE_OK) goto kernel_error;
  if (!ok) return PROFILE_RANK;
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(ws->lx, p, p), 1,
                                                        datamunge_cvec_f64_of(ws->xtwz, p),
                                                        datamunge_vec_f64_of(ws->beta, p));
  if (st != DATAMUNGE_OK) goto kernel_error;

  double rss = 0.0;
  for (size_t g = 0; g < data->num_groups; ++g) {
    const size_t* rows = gr->rows + gr->offsets[g];
    const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
    for (size_t a = 0; a < ng; ++a) {
      double fitted = 0.0;
      for (size_t j = 0; j < p; ++j) fitted += CM(data->x, rows[a], j) * ws->beta[j];
      ws->zg[a] = z[rows[a]] - fitted;
    }
    st = block_solve(ws, gr, g, q, ws->zg, 1, ws->minv_zg, 1);
    if (st != DATAMUNGE_OK) goto kernel_error;
    for (size_t a = 0; a < ng; ++a) rss += ws->zg[a] * ws->minv_zg[a];
  }

  *criterion = (double)n * log(kTwoPi) + log_det_sum + rss;
  if (!isfinite(*criterion)) return PROFILE_NONFINITE;
  return PROFILE_OK;

kernel_error:
  *kernel_status = st;
  return PROFILE_KERNEL;
}

/* ------------------------------------------------------------------ search objective */

/** @brief State of the working criterion as an optimiser objective. */
typedef struct Objective {
  const datamunge_stats_GLMMData* data; /**< Model. */
  const GroupRows* groups;              /**< Group rows. */
  Workspace* ws;                        /**< Scratch. */
  const double* z;                      /**< Frozen working response. */
  const double* w;                      /**< Frozen working precision. */
  double bound;                         /**< Box bound. */
} Objective;

/** @brief The criterion at @p x; out-of-box points and points where it cannot be evaluated give
 *         DBL_MAX / 4 (the C++ objective caught std::runtime_error and its subclasses). */
static datamunge_status objective_evaluate(void* self, const double* x, size_t n_theta, double* value) {
  Objective* o = (Objective*)self;
  const size_t q = o->data->z.cols;
  size_t index = 0;
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const double v = x[index++];
      if (!isfinite(v) || v < (i == j ? 0.0 : -o->bound) || v > o->bound) {
        *value = DBL_MAX / 4.0;
        return DATAMUNGE_OK;
      }
    }
  double criterion = 0.0;
  datamunge_status kernel_status = DATAMUNGE_OK;
  const int code = compute_profile(o->data, o->groups, x, n_theta, o->z, o->w, o->ws, &criterion, &kernel_status);
  if (code == PROFILE_OK) {
    *value = criterion;
    return DATAMUNGE_OK;
  }
  if (code == PROFILE_KERNEL && kernel_status != DATAMUNGE_RUNTIME_ERROR && kernel_status != DATAMUNGE_OVERFLOW &&
      kernel_status != DATAMUNGE_UNDERFLOW_ERROR)
    return kernel_status;
  *value = DBL_MAX / 4.0;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ fit */

/** @brief A growable array of fixed-width records. */
typedef struct Path {
  double* data;  /**< len * width values. */
  size_t len;    /**< Records. */
  size_t cap;    /**< Capacity in records. */
  size_t width;  /**< Values per record. */
} Path;

/** @brief Appends one record. */
static datamunge_status path_push(Path* path, const double* values) {
  if (path->len == path->cap) {
    const size_t cap = path->cap < 4 ? 4 : (path->cap > SIZE_MAX / 2 ? SIZE_MAX : path->cap * 2);
    size_t count = 0, bytes = 0;
    if (cap <= path->len || !mul_ok(cap, path->width == 0 ? 1 : path->width, &count) ||
        !mul_ok(count, sizeof(double), &bytes))
      return too_large();
    double* grown = (double*)datamunge_realloc(path->data, bytes);
    if (grown == NULL) return no_memory();
    path->data = grown;
    path->cap = cap;
  }
  if (path->width > 0) memcpy(path->data + path->len * path->width, values, path->width * sizeof(double));
  ++path->len;
  return DATAMUNGE_OK;
}

void datamunge_stats_GLMMFit_free(datamunge_stats_GLMMFit* fit) {
  if (fit == NULL) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->beta_path);
  datamunge_free(fit->effects_path);
  datamunge_free(fit->theta_path);
  datamunge_free(fit->change_path);
  datamunge_free(fit->criterion_path);
  memset(fit, 0, sizeof *fit);
}

/** @brief Per-fit scratch outside the criterion workspace. */
typedef struct FitScratch {
  double* z;         /**< n working responses. */
  double* w;         /**< n working precisions. */
  double* beta;      /**< p. */
  double* prev_beta; /**< p. */
  double* b;         /**< num_groups x q. */
  double* old_b;     /**< num_groups x q. */
  double* theta;     /**< n_theta. */
  double* old_theta; /**< n_theta. */
  double* lower;     /**< n_theta. */
  double* upper;     /**< n_theta. */
  double* polished;  /**< n_theta. */
  double* zt_minv_r; /**< q. */
  Path paths[5];     /**< beta, effects, theta, change, criterion. */
} FitScratch;

/** @brief Recomputes the working response and precision of every row from beta and b. */
static datamunge_status update_working(const datamunge_stats_GLMMData* data, const double* beta, const double* b,
                                       double* z, double* w, int check_eta, double* eta_out, double* mu_out) {
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  for (size_t i = 0; i < n; ++i) {
    double e = 0.0;
    for (size_t j = 0; j < p; ++j) e += CM(data->x, i, j) * beta[j];
    const double* bg = b + data->group_index[i] * q;
    for (size_t k = 0; k < q; ++k) e += CM(data->z, i, k) * bg[k];
    if (check_eta && !isfinite(e))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: nonfinite working linear predictor");
    double mu = 0.0;
    DATAMUNGE_TRY(working_row(data->family, e, data->y[i], &mu, &z[i], &w[i]));
    if (eta_out != NULL) eta_out[i] = e;
    if (mu_out != NULL) mu_out[i] = mu;
  }
  return DATAMUNGE_OK;
}

/** @brief Folds one coordinate's relative change into @p max_change; nonfinite states fail. */
static datamunge_status track_change(double old, double now, double* max_change) {
  if (!isfinite(now)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GLMM: nonfinite PQL state");
  const double v = fabs(now - old) / (1.0 + fabs(old));
  *max_change = *max_change < v ? v : *max_change;
  return DATAMUNGE_OK;
}

/** @brief The PQL iterations and every final quantity, into @p out (arrays preallocated). */
static datamunge_status fit_body(const datamunge_stats_GLMMData* data, const datamunge_stats_GLMMOptions* options,
                                 const GroupRows* gr, Workspace* ws, FitScratch* sc, datamunge_stats_GLMMFit* out) {
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const size_t groups = data->num_groups;
  const size_t n_theta = q * (q + 1) / 2;
  const size_t gq = groups * q;
  const datamunge_stats_GLMMFamily family = data->family;
  double* const beta = sc->beta;
  double* const b = sc->b;
  double* const theta = sc->theta;
  double* const lambda = out->lambda;

  {
    double mean_y = 0.0;
    for (size_t i = 0; i < n; ++i) mean_y += data->y[i];
    DATAMUNGE_TRY(clamp_mu(family, mean_y / (double)n, &mean_y));
    const double eta0 = family == DATAMUNGE_STATS_GLMM_BINOMIAL ? log(mean_y / (1.0 - mean_y)) : log(mean_y);
    if (data->has_intercept && p > 0) beta[0] = eta0;
  }
  {
    size_t idx = 0;
    const double diag = options->theta_bound < 1.0 ? options->theta_bound : 1.0;
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j <= i; ++j) {
        theta[idx] = (i == j) ? diag : 0.0;
        sc->lower[idx] = (i == j) ? 0.0 : -options->theta_bound;
        sc->upper[idx] = options->theta_bound;
        ++idx;
      }
  }
  if (options->has_fixed_random_intercept_sd) theta[0] = options->fixed_random_intercept_sd;
  DATAMUNGE_TRY(path_push(&sc->paths[0], beta));
  DATAMUNGE_TRY(path_push(&sc->paths[1], b));
  DATAMUNGE_TRY(path_push(&sc->paths[2], theta));
  out->converged = 0;
  memcpy(sc->prev_beta, beta, p * sizeof(double));

  Objective objective = {data, gr, ws, sc->z, sc->w, options->theta_bound};
  const datamunge_optim_ArbitraryFunction function = {&objective, objective_evaluate};
  datamunge_optim_DEOptions de = datamunge_optim_DEOptions_default();
  de.population_size = options->de_population_size;
  de.max_generations = options->de_max_generations;
  de.seed = options->seed;
  datamunge_optim_NelderMeadOptions nm = datamunge_optim_NelderMeadOptions_default();
  nm.max_iterations = 1000;
  nm.tolerance = 1e-10;

  double criterion = 0.0;
  datamunge_status kernel_status = DATAMUNGE_OK;
  for (size_t iter = 0; iter < options->max_iterations; ++iter) {
    DATAMUNGE_TRY(update_working(data, beta, b, sc->z, sc->w, 1, NULL, NULL));
    memcpy(sc->old_b, b, gq * sizeof(double));
    memcpy(sc->old_theta, theta, n_theta * sizeof(double));
    if (!options->has_fixed_random_intercept_sd) {
      double value = 0.0;
      DATAMUNGE_TRY(datamunge_optim_DifferentialEvolution_optimize(&de, &function, theta, n_theta, sc->lower, n_theta,
                                                                  sc->upper, n_theta, &value));
      memcpy(sc->polished, theta, n_theta * sizeof(double));
      DATAMUNGE_TRY(datamunge_optim_NelderMead_optimize(&nm, &function, sc->polished, n_theta, &value));
      double at_polished = 0.0, at_theta = 0.0;
      DATAMUNGE_TRY(objective_evaluate(&objective, sc->polished, n_theta, &at_polished));
      DATAMUNGE_TRY(objective_evaluate(&objective, theta, n_theta, &at_theta));
      if (at_polished < at_theta) {
        memcpy(theta, sc->polished, n_theta * sizeof(double));
        at_theta = at_polished; /* the criterion is a pure function of theta */
      }
      /* Include the exact zero-variance boundary, which random sampling cannot hit. */
      if (q == 1) {
        const double zero = 0.0;
        double at_zero = 0.0;
        DATAMUNGE_TRY(objective_evaluate(&objective, &zero, 1, &at_zero));
        if (at_zero <= at_theta) theta[0] = 0.0;
      }
    }
    DATAMUNGE_TRY(datamunge_stats_detail_build_lambda(theta, n_theta, q, datamunge_mat_f64_of(lambda, q, q)));

    DATAMUNGE_TRY(profile_status(
        compute_profile(data, gr, theta, n_theta, sc->z, sc->w, ws, &criterion, &kernel_status), kernel_status));
    memcpy(beta, ws->beta, p * sizeof(double));

    for (size_t g = 0; g < groups; ++g) {
      const size_t* rows = gr->rows + gr->offsets[g];
      const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
      for (size_t a = 0; a < ng; ++a) {
        double f = 0.0;
        for (size_t j = 0; j < p; ++j) f += CM(data->x, rows[a], j) * beta[j];
        ws->zg[a] = sc->z[rows[a]] - f;
      }
      DATAMUNGE_TRY(block_solve(ws, gr, g, q, ws->zg, 1, ws->minv_zg, 1));
      for (size_t k = 0; k < q; ++k) {
        double s = 0.0;
        for (size_t a = 0; a < ng; ++a) s += CM(data->z, rows[a], k) * ws->minv_zg[a];
        sc->zt_minv_r[k] = s;
      }
      for (size_t i2 = 0; i2 < q; ++i2) {
        double s = 0.0;
        for (size_t k = 0; k < q; ++k) {
          double lltk = 0.0;
          for (size_t c = 0; c < q; ++c) lltk += lambda[i2 * q + c] * lambda[k * q + c];
          s += lltk * sc->zt_minv_r[k];
        }
        b[g * q + i2] = s;
      }
    }

    double max_change = 0.0;
    for (size_t j = 0; j < p; ++j) DATAMUNGE_TRY(track_change(sc->prev_beta[j], beta[j], &max_change));
    for (size_t i = 0; i < gq; ++i) DATAMUNGE_TRY(track_change(sc->old_b[i], b[i], &max_change));
    for (size_t k = 0; k < n_theta; ++k) DATAMUNGE_TRY(track_change(sc->old_theta[k], theta[k], &max_change));
    memcpy(sc->prev_beta, beta, p * sizeof(double));
    out->iterations = iter + 1;
    DATAMUNGE_TRY(path_push(&sc->paths[0], beta));
    DATAMUNGE_TRY(path_push(&sc->paths[1], b));
    DATAMUNGE_TRY(path_push(&sc->paths[2], theta));
    DATAMUNGE_TRY(path_push(&sc->paths[3], &max_change));
    DATAMUNGE_TRY(path_push(&sc->paths[4], &criterion));
    if (max_change < options->tol) {
      out->converged = 1;
      break;
    }
  }

  out->covariance_at_boundary = 0;
  if (options->has_fixed_random_intercept_sd) {
    out->covariance_at_boundary = theta[0] == 0.0;
  } else {
    const double bound = options->theta_bound;
    const double scale = 1.0 < bound ? bound : 1.0;
    size_t index = 0;
    for (size_t i = 0; i < q; ++i)
      for (size_t j = 0; j <= i; ++j) {
        const double value = theta[index++];
        if ((i == j && value <= 1e-6 * scale) || fabs(value) >= bound * (1 - 1e-6)) out->covariance_at_boundary = 1;
      }
  }

  memcpy(out->coefficients, beta, p * sizeof(double));
  memcpy(out->random_effects, b, gq * sizeof(double));
  DATAMUNGE_TRY(update_working(data, beta, b, sc->z, sc->w, 0, out->linear_predictors, out->fitted));
  DATAMUNGE_TRY(profile_status(
      compute_profile(data, gr, theta, n_theta, sc->z, sc->w, ws, &criterion, &kernel_status), kernel_status));
  out->working_criterion = criterion;

  /* (X' M^-1 X)^-1 from the factor in ws->lx (ws->xtwx is free to hold the identity). */
  double* identity = ws->xtwx;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) identity[i * p + j] = (i == j) ? 1.0 : 0.0;
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(
      datamunge_cmat_f64_of(ws->lx, p, p), 1, datamunge_cmat_f64_of(identity, p, p),
      datamunge_mat_f64_of(out->fixed_effect_covariance, p, p)));
  for (size_t j = 0; j < p; ++j) {
    const double v = out->fixed_effect_covariance[j * p + j];
    out->standard_errors[j] = sqrt(0.0 < v ? v : 0.0);
    out->z_values[j] = out->coefficients[j] / out->standard_errors[j];
    double cdf = 0.0;
    DATAMUNGE_TRY(datamunge_random_normal_cdf(fabs(out->z_values[j]), 0.0, 1.0, &cdf));
    out->p_values[j] = 2.0 * (1.0 - cdf);
  }

  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < q; ++j) {
      double s = 0.0;
      for (size_t k = 0; k < q; ++k) s += lambda[i * q + k] * lambda[j * q + k];
      out->random_effect_covariance[i * q + j] = s;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glmm_fit(const datamunge_stats_GLMMData* data, const datamunge_stats_GLMMOptions* options,
                                          datamunge_stats_GLMMFit* out) {
  DATAMUNGE_TRY(datamunge_stats_glmm_check_options(options));
  DATAMUNGE_TRY(check_fit_data(data, options));
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const size_t groups = data->num_groups;
  const size_t n_theta = q * (q + 1) / 2;

  /* Result block: 4 p-vectors, p x p, 2 (q x q), groups x q, 2 n-vectors. Scratch: 2 n, 2 p,
   * 2 (groups x q), 5 n_theta, q. */
  size_t qq, pp, gq, total = 0, scratch_total = 0;
  if (!mul_ok(q, q, &qq) || !mul_ok(p, p, &pp) || !mul_ok(groups, q, &gq)) return too_large();
  const size_t parts[] = {p, p, p, p, pp, qq, qq, gq, n, n};
  for (size_t i = 0; i < sizeof parts / sizeof parts[0]; ++i)
    if (!add_ok(&total, parts[i])) return too_large();
  const size_t scratch_parts[] = {n, n, p, p, gq, gq, n_theta, n_theta, n_theta, n_theta, n_theta, q};
  for (size_t i = 0; i < sizeof scratch_parts / sizeof scratch_parts[0]; ++i)
    if (!add_ok(&scratch_total, scratch_parts[i])) return too_large();

  GroupRows gr = {NULL, NULL, 0};
  Workspace ws;
  memset(&ws, 0, sizeof ws);
  DATAMUNGE_TRY(group_rows_build(data, &gr));
  datamunge_status st = workspace_init(&ws, &gr, n, groups, p, q);
  double* block = NULL;
  double* scratch = NULL;
  if (st == DATAMUNGE_OK) {
    block = alloc_doubles(total);
    scratch = alloc_doubles(scratch_total);
    if (block == NULL || scratch == NULL) st = no_memory();
  }
  FitScratch sc;
  memset(&sc, 0, sizeof sc);
  datamunge_stats_GLMMFit fit;
  memset(&fit, 0, sizeof fit);
  if (st == DATAMUNGE_OK) {
    double** slots[] = {&sc.z,     &sc.w,         &sc.beta,  &sc.prev_beta, &sc.b,        &sc.old_b,
                        &sc.theta, &sc.old_theta, &sc.lower, &sc.upper,     &sc.polished, &sc.zt_minv_r};
    double* cursor = scratch;
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; ++i) {
      *slots[i] = cursor;
      cursor += scratch_parts[i];
    }
    const size_t widths[5] = {p, gq, n_theta, 1, 1};
    for (size_t i = 0; i < 5; ++i) sc.paths[i].width = widths[i];

    fit.n = n;
    fit.p = p;
    fit.q = q;
    fit.num_groups = groups;
    double** outs[] = {&fit.coefficients, &fit.standard_errors,          &fit.z_values, &fit.p_values,
                       &fit.fixed_effect_covariance, &fit.lambda, &fit.random_effect_covariance,
                       &fit.random_effects, &fit.linear_predictors, &fit.fitted};
    cursor = block;
    for (size_t i = 0; i < sizeof outs / sizeof outs[0]; ++i) {
      *outs[i] = cursor;
      cursor += parts[i];
    }
    st = fit_body(data, options, &gr, &ws, &sc, &fit);
  }
  datamunge_free(scratch);
  datamunge_free(ws.block);
  group_rows_free(&gr);
  if (st != DATAMUNGE_OK) {
    datamunge_free(block);
    for (size_t i = 0; i < 5; ++i) datamunge_free(sc.paths[i].data);
    return st;
  }
  fit.beta_path = sc.paths[0].data;
  fit.effects_path = sc.paths[1].data;
  fit.theta_path = sc.paths[2].data;
  fit.change_path = sc.paths[3].data;
  fit.criterion_path = sc.paths[4].data;
  *out = fit;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ diagnostics */

datamunge_status datamunge_stats_glmm_working_data(const datamunge_stats_GLMMData* data, const double* beta,
                                                   const double* effects, size_t iteration, size_t iterations,
                                                   double* eta, double* mu, double* weight, double* z) {
  if (iteration >= iterations)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "GLMM::working_data: iteration out of range");
  DATAMUNGE_TRY(check_shape(data));
  return update_working(data, beta, effects, z, weight, 0, eta, mu);
}

datamunge_status datamunge_stats_glmm_working_criterion_at(const datamunge_stats_GLMMData* data, const double* beta,
                                                           const double* effects, size_t iteration, size_t iterations,
                                                           const double* theta, size_t theta_size, double* out) {
  const size_t q = data->z.cols;
  if (theta_size != q * (q + 1) / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: wrong covariance-factor dimension");
  for (size_t i = 0; i < theta_size; ++i)
    if (!isfinite(theta[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLMM: factor entries must be finite");
  if (iteration >= iterations)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "GLMM::working_data: iteration out of range");
  DATAMUNGE_TRY(check_shape(data));
  const size_t n = data->x.rows;
  GroupRows gr = {NULL, NULL, 0};
  Workspace ws;
  memset(&ws, 0, sizeof ws);
  DATAMUNGE_TRY(group_rows_build(data, &gr));
  datamunge_status st = workspace_init(&ws, &gr, n, data->num_groups, data->x.cols, q);
  double* zw = NULL;
  if (st == DATAMUNGE_OK) {
    zw = n > SIZE_MAX / 2 ? NULL : alloc_doubles(2 * n);
    if (zw == NULL) st = n > SIZE_MAX / 2 ? too_large() : no_memory();
  }
  if (st == DATAMUNGE_OK) st = update_working(data, beta, effects, zw, zw + n, 0, NULL, NULL);
  if (st == DATAMUNGE_OK) {
    datamunge_status kernel_status = DATAMUNGE_OK;
    double criterion = 0.0;
    st = profile_status(compute_profile(data, &gr, theta, theta_size, zw, zw + n, &ws, &criterion, &kernel_status),
                        kernel_status);
    if (st == DATAMUNGE_OK) *out = criterion;
  }
  datamunge_free(zw);
  datamunge_free(ws.block);
  group_rows_free(&gr);
  return st;
}

void datamunge_stats_glmm_training_details(const datamunge_stats_GLMMData* data, const double* beta,
                                           const double* fitted, double* fixed_fit, double* residual) {
  for (size_t i = 0; i < data->x.rows; ++i) {
    double eta = 0.0;
    for (size_t j = 0; j < data->x.cols; ++j) eta += CM(data->x, i, j) * beta[j];
    fixed_fit[i] = datamunge_stats_glmm_inverse_link(data->family, eta);
    residual[i] = (data->y[i] - fitted[i]) / sqrt(variance_function(data->family, fitted[i]));
  }
}

void datamunge_stats_glmm_random_effect_std_devs(datamunge_cmat_f64 covariance, double* out) {
  for (size_t i = 0; i < covariance.rows; ++i) {
    const double v = CM(covariance, i, i);
    out[i] = sqrt(0.0 < v ? v : 0.0);
  }
}

datamunge_status datamunge_stats_glmm_random_effect_correlation(datamunge_cmat_f64 covariance, size_t i, size_t j,
                                                                double* out) {
  if (i >= covariance.rows || j >= covariance.rows || i >= covariance.cols || j >= covariance.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "GLMM: random-effect correlation coordinate out of range");
  const double sii = CM(covariance, i, i);
  const double sjj = CM(covariance, j, j);
  if (sii <= 0.0 || sjj <= 0.0) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = CM(covariance, i, j) / sqrt(sii * sjj);
  return DATAMUNGE_OK;
}

void datamunge_stats_glmm_theta_std_devs(const double* theta, size_t q, double* out) {
  for (size_t k = 0; k < q; ++k) {
    const double* row = theta + k * (k + 1) / 2;
    double v = 0.0;
    for (size_t j = 0; j <= k; ++j) v += row[j] * row[j];
    out[k] = sqrt(v);
  }
}

/** @brief Fitted parameter count of the working information criteria. */
static size_t parameter_count(size_t p, size_t q, int fixed_sd) { return p + (fixed_sd ? 0 : q * (q + 1) / 2); }

double datamunge_stats_glmm_aic(double working_criterion, size_t p, size_t q, int fixed_sd) {
  return working_criterion + 2.0 * (double)parameter_count(p, q, fixed_sd);
}

double datamunge_stats_glmm_bic(double working_criterion, size_t p, size_t q, int fixed_sd, size_t n) {
  return working_criterion + log((double)n) * (double)parameter_count(p, q, fixed_sd);
}

/* ------------------------------------------------------------------ simulation */

void datamunge_stats_GLMMSimulation_free(datamunge_stats_GLMMSimulation* sim) {
  if (sim == NULL) return;
  datamunge_free(sim->x);
  memset(sim, 0, sizeof *sim);
}

/** @brief Poisson variate of mean @p mu > 0: inversion by sequential multiplication of
 *         uniforms (Knuth) below 10, else the transformed rejection method PTRS of W. Hormann
 *         (1993), "The transformed rejection method for generating Poisson random variables",
 *         Insurance: Mathematics and Economics 12(1), 39-45 (implemented from the paper). */
static datamunge_status poisson_variate(datamunge_random_Source* source, double mu, double* out) {
  if (mu < 10.0) {
    const double limit = exp(-mu);
    double product = 1.0;
    double k = 0.0;
    for (;;) {
      double u = 0.0;
      DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
      product *= u;
      if (product <= limit) break;
      k += 1.0;
    }
    *out = k;
    return DATAMUNGE_OK;
  }
  const double slam = sqrt(mu);
  const double loglam = log(mu);
  const double b = 0.931 + 2.53 * slam;
  const double a = -0.059 + 0.02483 * b;
  const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
  const double v_r = 0.9277 - 3.6224 / (b - 2.0);
  for (;;) {
    double u = 0.0, v = 0.0;
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &v));
    u -= 0.5;
    const double us = 0.5 - fabs(u);
    const double k = floor((2.0 * a / us + b) * u + mu + 0.43);
    if (us >= 0.07 && v <= v_r) {
      *out = k;
      return DATAMUNGE_OK;
    }
    if (k < 0.0 || (us < 0.013 && v > us)) continue;
    if (log(v) + log(inv_alpha) - log(a / (us * us) + b) <= -mu + k * loglam - lgamma(k + 1.0)) {
      *out = k;
      return DATAMUNGE_OK;
    }
  }
}

datamunge_status datamunge_stats_glmm_simulate_random_intercepts(datamunge_stats_GLMMFamily family, size_t groups,
                                                                 size_t observations_per_group, double intercept,
                                                                 double slope, double random_intercept_sd,
                                                                 uint64_t seed, datamunge_stats_GLMMSimulation* out) {
  if ((family != DATAMUNGE_STATS_GLMM_BINOMIAL && family != DATAMUNGE_STATS_GLMM_POISSON) || groups < 2 ||
      observations_per_group < 2 || !isfinite(intercept) || !isfinite(slope) || !isfinite(random_intercept_sd) ||
      random_intercept_sd < 0 || groups > SIZE_MAX / observations_per_group)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_glmm_random_intercepts: invalid parameters");
  const size_t n = groups * observations_per_group;
  size_t total = 0;
  if (!add_ok(&total, groups) || n > (SIZE_MAX - total) / 4) return too_large();
  total += 4 * n;
  double* block = alloc_doubles(total);
  if (block == NULL) return total > SIZE_MAX / sizeof(double) - 1 ? too_large() : no_memory();
  datamunge_stats_GLMMSimulation sim;
  sim.n = n;
  sim.x = block;
  sim.y = sim.x + n;
  sim.true_effect = sim.y + n;
  sim.true_mean = sim.true_effect + n;
  double* effects = sim.true_mean + n;

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t g = 0; g < groups && st == DATAMUNGE_OK; ++g) {
    double draw = 0.0;
    st = datamunge_random_normal(&source, &draw);
    effects[g] = random_intercept_sd * draw;
  }
  size_t r = 0;
  for (size_t g = 0; g < groups && st == DATAMUNGE_OK; ++g)
    for (size_t j = 0; j < observations_per_group && st == DATAMUNGE_OK; ++j, ++r) {
      const double value = -1.0 + 2.0 * (double)j / (double)(observations_per_group - 1);
      const double eta = intercept + slope * value + effects[g];
      const double mu = datamunge_stats_glmm_inverse_link(family, eta);
      if (!isfinite(eta) || !isfinite(mu) || (family == DATAMUNGE_STATS_GLMM_POISSON && (mu > 1e6 || mu <= 0))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "simulate_glmm_random_intercepts: generating mean outside supported range");
        break;
      }
      sim.x[r] = value;
      sim.true_effect[r] = effects[g];
      sim.true_mean[r] = mu;
      if (family == DATAMUNGE_STATS_GLMM_BINOMIAL) {
        double u = 0.0;
        st = datamunge_random_uniform01(&source, &u);
        sim.y[r] = u < mu ? 1.0 : 0.0;
      } else {
        st = poisson_variate(&source, mu, &sim.y[r]);
      }
    }
  if (st != DATAMUNGE_OK) {
    datamunge_free(block);
    return st;
  }
  *out = sim;
  return DATAMUNGE_OK;
}
