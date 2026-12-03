/** @file lmm.c
 *  @brief Linear mixed models: the profiled (RE)ML criterion, its minimisation over the
 *         relative covariance factor theta, and the estimates and BLUPs at the optimum.
 *
 *  Literal port of the former C++ implementation (same loop and accumulation order, same dense
 *  Cholesky kernels). The criterion reuses one workspace for every evaluation of the search.
 */

#include <datamunge/stats/lmm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/differential_evolution.h>
#include <datamunge/optim/nelder_mead.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/mixed_model_formula.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief 2 pi, for the normal log-likelihood constant. */
static const double kTwoPi = 6.283185307179586476925286766559;

/** @brief Element (i, j) of a strided read-only matrix view. */
#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/** @brief Internal outcome of one criterion evaluation (messages are set only by the callers). */
enum {
  PROFILE_OK = 0,             /**< Evaluated. */
  PROFILE_BLOCK_NOT_PD = 1,   /**< A group's M_g is not positive definite. */
  PROFILE_RANK_DEFICIENT = 2, /**< X^T M^-1 X is not positive definite. */
  PROFILE_KERNEL = 3          /**< A kernel returned an error (its status is passed back). */
};

/** @brief Rows of each group in compressed form (ascending within a group), plus the layout of
 *         the per-group Cholesky factors. */
typedef struct GroupRows {
  size_t* offsets;        /**< num_groups + 1 offsets into rows. */
  size_t* rows;           /**< n row indices. */
  size_t* factor_offsets; /**< num_groups + 1 offsets of each ng x ng factor. */
  size_t max_size;        /**< Largest group. */
} GroupRows;

/** @brief Scratch for the criterion. */
typedef struct Workspace {
  double* lambda;  /**< q x q. */
  double* zl;      /**< max_ng x q. */
  double* m;       /**< max_ng x max_ng. */
  double* xg;      /**< max_ng x p. */
  double* minv_xg; /**< max_ng x p. */
  double* yg;      /**< max_ng. */
  double* minv_yg; /**< max_ng. */
  double* xtwx;    /**< p x p. */
  double* lx;      /**< p x p Cholesky factor of xtwx. */
  double* xtwy;    /**< p. */
  double* beta;    /**< p. */
  double* factors; /**< The Cholesky factor of every M_g (factor_offsets layout). */
  void* block;     /**< The single allocation. */
} Workspace;

/** @brief Result scalars of one criterion evaluation. */
typedef struct Profile {
  double sigma2;    /**< Profiled residual variance. */
  double criterion; /**< -2 (restricted) log-likelihood. */
} Profile;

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
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LMM: dimensions too large");
}

/** @brief The NO_MEMORY error. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "LMM: out of memory"); }

/** @brief Allocates @p count doubles (zeroed), or NULL; checks the byte size. */
static double* alloc_doubles(size_t count) {
  if (count > SIZE_MAX / sizeof(double) - 1) return NULL;
  return (double*)datamunge_calloc(count + 1, sizeof(double));
}

/** @brief Validates @p data. */
static datamunge_status check_data(const datamunge_stats_LMMData* data) {
  const size_t n = data->x.rows;
  if (data->z.rows != n || (n > 0 && (data->y == NULL || data->group_index == NULL)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LMM: response, design, random-effect design and group sizes must agree");
  if (data->z.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LMM: random-effects term has no terms (no intercept, no slopes)");
  for (size_t i = 0; i < n; ++i)
    if (data->group_index[i] >= data->num_groups)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LMM: group index out of range");
  return DATAMUNGE_OK;
}

/** @brief Releases @p gr. */
static void group_rows_free(GroupRows* gr) {
  datamunge_free(gr->offsets);
  datamunge_free(gr->rows);
  datamunge_free(gr->factor_offsets);
  gr->offsets = NULL;
  gr->rows = NULL;
  gr->factor_offsets = NULL;
}

/** @brief Builds the compressed group rows (a counting sort keeps rows ascending). */
static datamunge_status group_rows_build(const datamunge_stats_LMMData* data, GroupRows* gr) {
  const size_t n = data->x.rows;
  const size_t groups = data->num_groups;
  gr->max_size = 0;
  if (groups > SIZE_MAX / sizeof(size_t) - 1 || n > SIZE_MAX / sizeof(size_t) - 1) return too_large();
  gr->offsets = (size_t*)datamunge_calloc(groups + 1, sizeof(size_t));
  gr->factor_offsets = (size_t*)datamunge_calloc(groups + 1, sizeof(size_t));
  gr->rows = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (gr->offsets == NULL || gr->rows == NULL || gr->factor_offsets == NULL) {
    group_rows_free(gr);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) ++gr->offsets[data->group_index[i] + 1];
  for (size_t g = 0; g < groups; ++g) {
    const size_t size = gr->offsets[g + 1];
    size_t square = 0;
    if (size > gr->max_size) gr->max_size = size;
    gr->factor_offsets[g + 1] = gr->factor_offsets[g];
    if (!mul_ok(size, size, &square) || !add_ok(&gr->factor_offsets[g + 1], square)) {
      group_rows_free(gr);
      return too_large();
    }
    gr->offsets[g + 1] += gr->offsets[g];
  }
  /* Place rows with a moving cursor per group (offsets[g] advances to offsets[g + 1]), then
   * shift the offsets back. */
  for (size_t i = 0; i < n; ++i) gr->rows[gr->offsets[data->group_index[i]]++] = i;
  for (size_t g = groups; g > 0; --g) gr->offsets[g] = gr->offsets[g - 1];
  gr->offsets[0] = 0;
  return DATAMUNGE_OK;
}

/** @brief Allocates the criterion scratch. */
static datamunge_status workspace_init(Workspace* ws, const GroupRows* gr, size_t groups, size_t p, size_t q) {
  const size_t max_ng = gr->max_size;
  size_t qq, ngq, ngng, ngp, pp, total = 0;
  if (!mul_ok(q, q, &qq) || !mul_ok(max_ng, q, &ngq) || !mul_ok(max_ng, max_ng, &ngng) || !mul_ok(max_ng, p, &ngp) ||
      !mul_ok(p, p, &pp))
    return too_large();
  const size_t parts[] = {qq, ngq, ngng, ngp, ngp, max_ng, max_ng, pp, pp, p, p, gr->factor_offsets[groups]};
  for (size_t i = 0; i < sizeof parts / sizeof parts[0]; ++i)
    if (!add_ok(&total, parts[i])) return too_large();
  double* block = alloc_doubles(total);
  if (block == NULL) return total > SIZE_MAX / sizeof(double) - 1 ? too_large() : no_memory();
  ws->block = block;
  ws->lambda = block;
  block += qq;
  ws->zl = block;
  block += ngq;
  ws->m = block;
  block += ngng;
  ws->xg = block;
  block += ngp;
  ws->minv_xg = block;
  block += ngp;
  ws->yg = block;
  block += max_ng;
  ws->minv_yg = block;
  block += max_ng;
  ws->xtwx = block;
  block += pp;
  ws->lx = block;
  block += pp;
  ws->xtwy = block;
  block += p;
  ws->beta = block;
  block += p;
  ws->factors = block;
  return DATAMUNGE_OK;
}

/** @brief Validates @p data and prepares the group rows and the workspace. */
static datamunge_status prepare(const datamunge_stats_LMMData* data, GroupRows* gr, Workspace* ws) {
  DATAMUNGE_TRY(check_data(data));
  DATAMUNGE_TRY(group_rows_build(data, gr));
  const datamunge_status st = workspace_init(ws, gr, data->num_groups, data->x.cols, data->z.cols);
  if (st != DATAMUNGE_OK) group_rows_free(gr);
  return st;
}

/** @brief Read-only view of group @p g's factor. */
static datamunge_cmat_f64 factor_view(const Workspace* ws, const GroupRows* gr, size_t g) {
  const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
  return datamunge_cmat_f64_of(ws->factors + gr->factor_offsets[g], ng, ng);
}

/** @brief The profiled criterion at @p theta (the former compute_profile()).
 *
 *  On PROFILE_OK, ws->beta holds the GLS estimate, ws->lx the Cholesky factor of X^T M^-1 X and
 *  ws->factors the factor of every M_g.
 *  @return A PROFILE_* code; *kernel_status is set for PROFILE_KERNEL. */
static int compute_profile(const datamunge_stats_LMMData* data, const GroupRows* gr, const double* theta,
                           size_t theta_size, Workspace* ws, Profile* out, datamunge_status* kernel_status) {
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const double* lambda = ws->lambda;
  datamunge_status st = datamunge_stats_detail_build_lambda(theta, theta_size, q, datamunge_mat_f64_of(ws->lambda, q, q));
  if (st != DATAMUNGE_OK) goto kernel_error;

  for (size_t i = 0; i < p * p; ++i) ws->xtwx[i] = 0.0;
  for (size_t j = 0; j < p; ++j) ws->xtwy[j] = 0.0;
  double log_det_sum = 0.0;

  for (size_t g = 0; g < data->num_groups; ++g) {
    const size_t* rows = gr->rows + gr->offsets[g];
    const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
    double* l = ws->factors + gr->factor_offsets[g];

    for (size_t a = 0; a < ng; ++a) /* Z_g * Lambda (Lambda lower triangular) */
      for (size_t k = 0; k < q; ++k) {
        double s = 0.0;
        for (size_t c = k; c < q; ++c) s += CM(data->z, rows[a], c) * lambda[c * q + k];
        ws->zl[a * q + k] = s;
      }
    for (size_t a = 0; a < ng; ++a) /* Z_g*Lambda*Lambda'*Z_g' + I */
      for (size_t b = 0; b < ng; ++b) {
        double s = (a == b) ? 1.0 : 0.0;
        for (size_t k = 0; k < q; ++k) s += ws->zl[a * q + k] * ws->zl[b * q + k];
        ws->m[a * ng + b] = s;
      }
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(ws->m, ng, ng), datamunge_mat_f64_of(l, ng, ng), &ok);
    if (st != DATAMUNGE_OK) goto kernel_error;
    if (!ok) return PROFILE_BLOCK_NOT_PD;
    double log_det = 0.0;
    for (size_t a = 0; a < ng; ++a) log_det += 2.0 * log(l[a * ng + a]);
    log_det_sum += log_det;

    for (size_t a = 0; a < ng; ++a) {
      for (size_t j = 0; j < p; ++j) ws->xg[a * p + j] = CM(data->x, rows[a], j);
      ws->yg[a] = data->y[rows[a]];
    }
    const datamunge_cmat_f64 lv = datamunge_cmat_f64_of(l, ng, ng);
    st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(lv, 1, datamunge_cmat_f64_of(ws->xg, ng, p),
                                                                 datamunge_mat_f64_of(ws->minv_xg, ng, p));
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_CholeskyDecomposition_solve_f64(lv, 1, datamunge_cvec_f64_of(ws->yg, ng),
                                                            datamunge_vec_f64_of(ws->minv_yg, ng));
    if (st != DATAMUNGE_OK) goto kernel_error;

    for (size_t j1 = 0; j1 < p; ++j1) {
      for (size_t j2 = 0; j2 < p; ++j2) {
        double s = 0.0;
        for (size_t a = 0; a < ng; ++a) s += ws->xg[a * p + j1] * ws->minv_xg[a * p + j2];
        ws->xtwx[j1 * p + j2] += s;
      }
      double sy = 0.0;
      for (size_t a = 0; a < ng; ++a) sy += ws->xg[a * p + j1] * ws->minv_yg[a];
      ws->xtwy[j1] += sy;
    }
  }

  int ok = 0;
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(ws->xtwx, p, p), datamunge_mat_f64_of(ws->lx, p, p), &ok);
  if (st != DATAMUNGE_OK) goto kernel_error;
  if (!ok) return PROFILE_RANK_DEFICIENT;
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(ws->lx, p, p), 1,
                                                        datamunge_cvec_f64_of(ws->xtwy, p),
                                                        datamunge_vec_f64_of(ws->beta, p));
  if (st != DATAMUNGE_OK) goto kernel_error;

  double rss = 0.0;
  for (size_t g = 0; g < data->num_groups; ++g) {
    const size_t* rows = gr->rows + gr->offsets[g];
    const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
    for (size_t a = 0; a < ng; ++a) {
      double fitted = 0.0;
      for (size_t j = 0; j < p; ++j) fitted += CM(data->x, rows[a], j) * ws->beta[j];
      ws->yg[a] = data->y[rows[a]] - fitted;
    }
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(factor_view(ws, gr, g), 1, datamunge_cvec_f64_of(ws->yg, ng),
                                                          datamunge_vec_f64_of(ws->minv_yg, ng));
    if (st != DATAMUNGE_OK) goto kernel_error;
    for (size_t a = 0; a < ng; ++a) rss += ws->yg[a] * ws->minv_yg[a];
  }

  double log_det_xtwx = 0.0;
  for (size_t j = 0; j < p; ++j) log_det_xtwx += 2.0 * log(ws->lx[j * p + j]);

  if (data->reml) {
    const double dfree = (double)(n - p);
    out->sigma2 = rss / dfree;
    out->criterion = dfree * log(kTwoPi) + dfree * log(out->sigma2) + dfree + log_det_sum + log_det_xtwx;
  } else {
    const double nd = (double)n;
    out->sigma2 = rss / nd;
    out->criterion = nd * log(kTwoPi) + nd * log(out->sigma2) + nd + log_det_sum;
  }
  return PROFILE_OK;

kernel_error:
  *kernel_status = st;
  return PROFILE_KERNEL;
}

/** @brief Maps a compute_profile() code to a status with the C++ message. */
static datamunge_status profile_status(int code, datamunge_status kernel_status) {
  switch (code) {
  case PROFILE_OK:
    return DATAMUNGE_OK;
  case PROFILE_BLOCK_NOT_PD:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LMM: variance-component matrix is not positive definite");
  case PROFILE_RANK_DEFICIENT:
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LMM: fixed-effects design is rank-deficient");
  default:
    return kernel_status;
  }
}

/** @brief State of the criterion as an optimiser objective. */
typedef struct Objective {
  const datamunge_stats_LMMData* data; /**< Model. */
  const GroupRows* groups;             /**< Group rows. */
  Workspace* ws;                       /**< Scratch. */
} Objective;

/** @brief The criterion at @p x; points where it cannot be evaluated give DBL_MAX / 4 (the C++
 *         objective caught std::runtime_error and its subclasses). */
static datamunge_status objective_evaluate(void* self, const double* x, size_t n, double* value) {
  Objective* o = (Objective*)self;
  Profile pr = {0.0, 0.0};
  datamunge_status kernel_status = DATAMUNGE_OK;
  const int code = compute_profile(o->data, o->groups, x, n, o->ws, &pr, &kernel_status);
  if (code == PROFILE_OK) {
    *value = pr.criterion;
    return DATAMUNGE_OK;
  }
  if (code == PROFILE_KERNEL && kernel_status != DATAMUNGE_RUNTIME_ERROR && kernel_status != DATAMUNGE_OVERFLOW &&
      kernel_status != DATAMUNGE_UNDERFLOW_ERROR)
    return kernel_status;
  *value = DBL_MAX / 4.0;
  return DATAMUNGE_OK;
}

datamunge_stats_LMMOptions datamunge_stats_LMMOptions_default(void) {
  datamunge_stats_LMMOptions o;
  o.reml = 1;
  o.de_population_size = 40;
  o.de_max_generations = 300;
  o.theta_bound = 5.0;
  o.seed = 42;
  return o;
}

void datamunge_stats_LMMFit_free(datamunge_stats_LMMFit* fit) {
  if (fit == NULL) return;
  datamunge_free(fit->theta);
  memset(fit, 0, sizeof *fit);
}

/** @brief Shared body of deviance_at and residual_variance_at. */
static datamunge_status profile_at(const datamunge_stats_LMMData* data, const double* theta, size_t theta_size,
                                   const char* what, int want_sigma2, double* out) {
  const size_t q = data->z.cols;
  if (theta_size != q * (q + 1) / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: theta must have q(q+1)/2 entries", what);
  GroupRows gr = {NULL, NULL, NULL, 0};
  Workspace ws;
  memset(&ws, 0, sizeof ws);
  DATAMUNGE_TRY(prepare(data, &gr, &ws));
  Profile pr = {0.0, 0.0};
  datamunge_status kernel_status = DATAMUNGE_OK;
  const int code = compute_profile(data, &gr, theta, theta_size, &ws, &pr, &kernel_status);
  datamunge_free(ws.block);
  group_rows_free(&gr);
  DATAMUNGE_TRY(profile_status(code, kernel_status));
  *out = want_sigma2 ? pr.sigma2 : pr.criterion;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lmm_deviance_at(const datamunge_stats_LMMData* data, const double* theta,
                                                 size_t theta_size, double* out) {
  return profile_at(data, theta, theta_size, "LMM::deviance_at", 0, out);
}

datamunge_status datamunge_stats_lmm_residual_variance_at(const datamunge_stats_LMMData* data, const double* theta,
                                                          size_t theta_size, double* out) {
  return profile_at(data, theta, theta_size, "LMM::residual_variance_at", 1, out);
}

void datamunge_stats_lmm_marginal_fitted_values(datamunge_cmat_f64 x, const double* beta, double* out) {
  for (size_t i = 0; i < x.rows; ++i) {
    out[i] = 0.0;
    for (size_t j = 0; j < x.cols; ++j) out[i] += CM(x, i, j) * beta[j];
  }
}

/** @brief Scratch of the search and the BLUP pass. */
typedef struct FitScratch {
  double* lower;     /**< n_theta. */
  double* upper;     /**< n_theta. */
  double* theta0;    /**< n_theta. */
  double* polished;  /**< n_theta. */
  double* zt_minv_r; /**< q. */
  double* b;         /**< q. */
  double* gmat;      /**< q x q. */
  double* zg_g;      /**< max_ng x q. */
  double* w;         /**< max_ng x q. */
} FitScratch;

/** @brief Searches theta and computes every fitted quantity into @p out (arrays preallocated). */
static datamunge_status fit_body(const datamunge_stats_LMMData* data, const datamunge_stats_LMMOptions* options,
                                 const GroupRows* gr, Workspace* ws, const FitScratch* sc, datamunge_stats_LMMFit* out) {
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const size_t n_theta = q * (q + 1) / 2;

  size_t idx = 0;
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j <= i; ++j) {
      if (i == j) {
        sc->lower[idx] = 0.0;
        sc->upper[idx] = options->theta_bound;
        sc->theta0[idx] = 1.0;
      } else {
        sc->lower[idx] = -options->theta_bound;
        sc->upper[idx] = options->theta_bound;
        sc->theta0[idx] = 0.0;
      }
      ++idx;
    }

  Objective objective = {data, gr, ws};
  const datamunge_optim_ArbitraryFunction function = {&objective, objective_evaluate};
  datamunge_optim_DEOptions de = datamunge_optim_DEOptions_default();
  de.population_size = options->de_population_size;
  de.max_generations = options->de_max_generations;
  de.seed = options->seed;
  double value = 0.0;
  DATAMUNGE_TRY(datamunge_optim_DifferentialEvolution_optimize(&de, &function, sc->theta0, n_theta, sc->lower, n_theta,
                                                              sc->upper, n_theta, &value));
  /* DE finds the basin; Nelder-Mead from its best point resolves the optimum to ~1e-8. */
  memcpy(sc->polished, sc->theta0, n_theta * sizeof(double));
  datamunge_optim_NelderMeadOptions nm = datamunge_optim_NelderMeadOptions_default();
  nm.max_iterations = 4000;
  nm.tolerance = 1e-12;
  DATAMUNGE_TRY(datamunge_optim_NelderMead_optimize(&nm, &function, sc->polished, n_theta, &value));
  double at_polished = 0.0, at_theta0 = 0.0;
  DATAMUNGE_TRY(objective_evaluate(&objective, sc->polished, n_theta, &at_polished));
  DATAMUNGE_TRY(objective_evaluate(&objective, sc->theta0, n_theta, &at_theta0));
  if (at_polished < at_theta0) memcpy(sc->theta0, sc->polished, n_theta * sizeof(double));

  /* Lambda and Lambda * diag(+-1) give the same covariance: make Lambda's diagonal non-negative. */
  double* lambda = out->lambda;
  DATAMUNGE_TRY(datamunge_stats_detail_build_lambda(sc->theta0, n_theta, q, datamunge_mat_f64_of(lambda, q, q)));
  for (size_t k = 0; k < q; ++k)
    if (lambda[k * q + k] < 0.0)
      for (size_t i = k; i < q; ++i) lambda[i * q + k] = -lambda[i * q + k];
  idx = 0;
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j <= i; ++j) out->theta[idx++] = lambda[i * q + j];

  Profile final_fit = {0.0, 0.0};
  datamunge_status kernel_status = DATAMUNGE_OK;
  DATAMUNGE_TRY(
      profile_status(compute_profile(data, gr, out->theta, n_theta, ws, &final_fit, &kernel_status), kernel_status));
  memcpy(out->coefficients, ws->beta, p * sizeof(double));
  out->sigma2 = final_fit.sigma2;
  out->sigma = sqrt(out->sigma2);
  out->deviance = final_fit.criterion;
  const double sigma2 = out->sigma2;

  /* sigma^2 (X^T M^-1 X)^-1 from the factor in ws->lx (ws->xtwx is free to hold the identity). */
  double* identity = ws->xtwx;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) identity[i * p + j] = (i == j) ? 1.0 : 0.0;
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(
      datamunge_cmat_f64_of(ws->lx, p, p), 1, datamunge_cmat_f64_of(identity, p, p),
      datamunge_mat_f64_of(out->fixed_effect_covariance, p, p)));
  for (size_t i = 0; i < p * p; ++i) out->fixed_effect_covariance[i] *= sigma2;
  for (size_t j = 0; j < p; ++j) {
    const double v = out->fixed_effect_covariance[j * p + j];
    out->standard_errors[j] = sqrt(0.0 < v ? v : 0.0);
    out->z_values[j] = out->coefficients[j] / out->standard_errors[j];
    double cdf = 0.0;
    DATAMUNGE_TRY(datamunge_random_normal_cdf(fabs(out->z_values[j]), 0.0, 1.0, &cdf));
    out->p_values[j] = 2.0 * (1.0 - cdf);
  }

  /* Sigma = sigma^2 * Lambda * Lambda' (the random-effect covariance matrix). */
  for (size_t i = 0; i < q; ++i)
    for (size_t j = 0; j < q; ++j) {
      double s = 0.0;
      for (size_t k = 0; k < q; ++k) s += lambda[i * q + k] * lambda[j * q + k];
      out->random_effect_covariance[i * q + j] = sigma2 * s;
    }

  /* BLUPs: b_g = Lambda*Lambda' * Z_g' * M_g^-1 * r_g, with the factors of the final profile. */
  double* const zt_minv_r = sc->zt_minv_r;
  double* const b = sc->b;
  double* const gmat = sc->gmat;
  double* const zg_g = sc->zg_g;
  for (size_t g = 0; g < data->num_groups; ++g) {
    const size_t* rows = gr->rows + gr->offsets[g];
    const size_t ng = gr->offsets[g + 1] - gr->offsets[g];
    const datamunge_cmat_f64 lv = factor_view(ws, gr, g);
    for (size_t a = 0; a < ng; ++a) {
      double f = 0.0;
      for (size_t j = 0; j < p; ++j) f += CM(data->x, rows[a], j) * out->coefficients[j];
      ws->yg[a] = data->y[rows[a]] - f;
    }
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(lv, 1, datamunge_cvec_f64_of(ws->yg, ng),
                                                                   datamunge_vec_f64_of(ws->minv_yg, ng)));

    for (size_t k = 0; k < q; ++k) {
      double s = 0.0;
      for (size_t a = 0; a < ng; ++a) s += CM(data->z, rows[a], k) * ws->minv_yg[a];
      zt_minv_r[k] = s;
    }
    for (size_t i = 0; i < q; ++i) {
      double s = 0.0;
      for (size_t k = 0; k < q; ++k) {
        double lltk = 0.0;
        for (size_t c = 0; c < q; ++c) lltk += lambda[i * q + c] * lambda[k * q + c];
        s += lltk * zt_minv_r[k];
      }
      b[i] = s;
    }
    memcpy(out->random_effects + g * q, b, q * sizeof(double));

    /* Conditional variances: sigma^2 (G - G Z_g' M_g^-1 Z_g G), G = Lambda Lambda'. */
    for (size_t i = 0; i < q * q; ++i) gmat[i] = 0.0;
    for (size_t i = 0; i < ng * q; ++i) zg_g[i] = 0.0;
    for (size_t i = 0; i < q; ++i)
      for (size_t k = 0; k < q; ++k)
        for (size_t c = 0; c < q; ++c) gmat[i * q + k] += lambda[i * q + c] * lambda[k * q + c];
    for (size_t a = 0; a < ng; ++a)
      for (size_t k = 0; k < q; ++k)
        for (size_t c = 0; c < q; ++c) zg_g[a * q + k] += CM(data->z, rows[a], c) * gmat[c * q + k];
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(lv, 1, datamunge_cmat_f64_of(zg_g, ng, q),
                                                                         datamunge_mat_f64_of(sc->w, ng, q)));
    for (size_t i = 0; i < q; ++i) {
      double reduction = 0.0;
      for (size_t a = 0; a < ng; ++a) reduction += zg_g[a * q + i] * sc->w[a * q + i];
      const double v = sigma2 * (gmat[i * q + i] - reduction);
      out->conditional_variances[g * q + i] = 0.0 < v ? v : 0.0;
    }

    for (size_t a = 0; a < ng; ++a) {
      double shift = 0.0;
      for (size_t k = 0; k < q; ++k) shift += CM(data->z, rows[a], k) * b[k];
      double f = 0.0;
      for (size_t j = 0; j < p; ++j) f += CM(data->x, rows[a], j) * out->coefficients[j];
      out->fitted[rows[a]] = f + shift;
      out->residuals[rows[a]] = data->y[rows[a]] - out->fitted[rows[a]];
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lmm_fit(const datamunge_stats_LMMData* data, const datamunge_stats_LMMOptions* options,
                                         datamunge_stats_LMMFit* out) {
  DATAMUNGE_TRY(check_data(data));
  const size_t n = data->x.rows;
  const size_t p = data->x.cols;
  const size_t q = data->z.cols;
  const size_t groups = data->num_groups;
  if (groups < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LMM: grouping factor must have at least 2 distinct levels");
  if (n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LMM: not enough complete observations to fit the fixed effects");

  /* Result block: theta, lambda, 4 p-vectors, p x p, q x q, 2 (groups x q), 2 n-vectors. */
  size_t qq, pp, gq, total = 0;
  if (!mul_ok(q, q, &qq) || !mul_ok(p, p, &pp) || !mul_ok(groups, q, &gq)) return too_large();
  const size_t n_theta = q * (q + 1) / 2;
  const size_t parts[] = {n_theta, qq, p, p, p, p, pp, qq, gq, gq, n, n};
  for (size_t i = 0; i < sizeof parts / sizeof parts[0]; ++i)
    if (!add_ok(&total, parts[i])) return too_large();

  GroupRows gr = {NULL, NULL, NULL, 0};
  Workspace ws;
  memset(&ws, 0, sizeof ws);
  DATAMUNGE_TRY(prepare(data, &gr, &ws));

  /* Search scratch: 4 n_theta, 2 q, q x q, 2 (max_ng x q). */
  size_t ngq = 0, search_total = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!mul_ok(gr.max_size, q, &ngq)) st = too_large();
  const size_t search_parts[] = {n_theta, n_theta, n_theta, n_theta, q, q, qq, ngq, ngq};
  for (size_t i = 0; st == DATAMUNGE_OK && i < sizeof search_parts / sizeof search_parts[0]; ++i)
    if (!add_ok(&search_total, search_parts[i])) st = too_large();
  double* block = NULL;
  double* search = NULL;
  if (st == DATAMUNGE_OK) {
    block = alloc_doubles(total);
    search = alloc_doubles(search_total);
    if (block == NULL || search == NULL) st = no_memory();
  }
  datamunge_stats_LMMFit fit;
  memset(&fit, 0, sizeof fit);
  if (st == DATAMUNGE_OK) {
    FitScratch sc;
    sc.lower = search;
    sc.upper = sc.lower + n_theta;
    sc.theta0 = sc.upper + n_theta;
    sc.polished = sc.theta0 + n_theta;
    sc.zt_minv_r = sc.polished + n_theta;
    sc.b = sc.zt_minv_r + q;
    sc.gmat = sc.b + q;
    sc.zg_g = sc.gmat + qq;
    sc.w = sc.zg_g + ngq;

    fit.n = n;
    fit.p = p;
    fit.q = q;
    fit.num_groups = groups;
    fit.theta = block;
    fit.lambda = fit.theta + n_theta;
    fit.coefficients = fit.lambda + qq;
    fit.standard_errors = fit.coefficients + p;
    fit.z_values = fit.standard_errors + p;
    fit.p_values = fit.z_values + p;
    fit.fixed_effect_covariance = fit.p_values + p;
    fit.random_effect_covariance = fit.fixed_effect_covariance + pp;
    fit.random_effects = fit.random_effect_covariance + qq;
    fit.conditional_variances = fit.random_effects + gq;
    fit.fitted = fit.conditional_variances + gq;
    fit.residuals = fit.fitted + n;
    st = fit_body(data, options, &gr, &ws, &sc, &fit);
  }
  datamunge_free(search);
  datamunge_free(ws.block);
  group_rows_free(&gr);
  if (st != DATAMUNGE_OK) {
    datamunge_free(block);
    return st;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lmm_group_least_squares_effects(const datamunge_stats_LMMData* data,
                                                                 const double* beta, double* out) {
  DATAMUNGE_TRY(check_data(data));
  const size_t n = data->x.rows;
  const size_t q = data->z.cols;
  size_t gq = 0, qq = 0, work_total = 0;
  if (!mul_ok(data->num_groups, q, &gq) || !mul_ok(q, q, &qq) || !add_ok(&work_total, qq) ||
      !add_ok(&work_total, qq) || !add_ok(&work_total, q))
    return too_large();
  GroupRows gr = {NULL, NULL, NULL, 0};
  DATAMUNGE_TRY(group_rows_build(data, &gr));
  double* marginal = alloc_doubles(n);
  double* work = alloc_doubles(work_total);
  if (marginal == NULL || work == NULL) {
    datamunge_free(marginal);
    datamunge_free(work);
    group_rows_free(&gr);
    return no_memory();
  }
  double* ztz = work;
  double* factor = ztz + qq;
  double* ztr = factor + qq;
  datamunge_stats_lmm_marginal_fitted_values(data->x, beta, marginal);
  for (size_t i = 0; i < gq; ++i) out[i] = NAN;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t g = 0; g < data->num_groups && st == DATAMUNGE_OK; ++g) {
    const size_t* rows = gr.rows + gr.offsets[g];
    const size_t ng = gr.offsets[g + 1] - gr.offsets[g];
    for (size_t i = 0; i < qq; ++i) ztz[i] = 0.0;
    for (size_t i = 0; i < q; ++i) ztr[i] = 0.0;
    for (size_t a = 0; a < ng; ++a) {
      const size_t r = rows[a];
      for (size_t i = 0; i < q; ++i) {
        ztr[i] += CM(data->z, r, i) * (data->y[r] - marginal[r]);
        for (size_t k = 0; k < q; ++k) ztz[i * q + k] += CM(data->z, r, i) * CM(data->z, r, k);
      }
    }
    if (ng < q) continue;
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(ztz, q, q), datamunge_mat_f64_of(factor, q, q), &ok);
    if (st != DATAMUNGE_OK || !ok) continue;
    int well_conditioned = 1;
    for (size_t i = 0; i < q; ++i) {
      const double d = ztz[i * q + i];
      well_conditioned = well_conditioned && factor[i * q + i] > 1e-8 * sqrt(d < 1.0 ? 1.0 : d);
    }
    if (well_conditioned)
      st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(factor, q, q), 1,
                                                            datamunge_cvec_f64_of(ztr, q),
                                                            datamunge_vec_f64_of(out + g * q, q));
  }
  datamunge_free(marginal);
  datamunge_free(work);
  group_rows_free(&gr);
  return st;
}

void datamunge_stats_lmm_random_effect_std_devs(datamunge_cmat_f64 covariance, double* out) {
  for (size_t i = 0; i < covariance.rows; ++i) {
    const double v = CM(covariance, i, i);
    out[i] = sqrt(0.0 < v ? v : 0.0);
  }
}

datamunge_status datamunge_stats_lmm_random_effect_correlation(datamunge_cmat_f64 covariance, size_t i, size_t j,
                                                               double* out) {
  if (i >= covariance.rows || j >= covariance.rows || i >= covariance.cols || j >= covariance.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "LMM::random_effect_correlation: index out of range");
  const double sii = CM(covariance, i, i);
  const double sjj = CM(covariance, j, j);
  if (sii <= 0.0 || sjj <= 0.0) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = CM(covariance, i, j) / sqrt(sii * sjj);
  return DATAMUNGE_OK;
}

double datamunge_stats_lmm_aic(double deviance, size_t p, size_t q) {
  const size_t k = p + q * (q + 1) / 2 + 1;
  return deviance + 2.0 * (double)k;
}

double datamunge_stats_lmm_bic(double deviance, size_t p, size_t q, size_t n) {
  const size_t k = p + q * (q + 1) / 2 + 1;
  return deviance + log((double)n) * (double)k;
}
