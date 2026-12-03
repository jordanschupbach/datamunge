/** @file inla.c
 *  @brief Dense conditional Gaussian approximations and bounded hyperparameter quadrature
 *         (implements datamunge/bayes/inla.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/distributions.h>
#include <datamunge/bayes/inla.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/differential_evolution.h>

#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Maximum integrated hyperparameter dimension (grid cost grows exponentially).
 *  Beyond this EmpiricalBayes is the only practical strategy (R-INLA gives the same advice). */
#define INLA_MAX_GRID_THETA_DIM ((size_t)4)

/** @brief std::max(a, b) for doubles (returns a unless a < b). */
static double max_d(double a, double b) { return a < b ? b : a; }
/** @brief std::min(a, b) for doubles (returns a unless b < a). */
static double min_d(double a, double b) { return b < a ? b : a; }

/** @brief Reusable buffers of one model evaluation (sized by n observations and p latents). */
typedef struct inla_workspace {
  double* x;              /**< Current latent state (p). */
  double* eta;            /**< Current linear predictor (n). */
  double* x_new;          /**< Proposed latent state (p). */
  double* eta_new;        /**< Proposed linear predictor (n). */
  double* score;          /**< Likelihood scores (n). */
  double* curvature;      /**< Likelihood curvatures (n). */
  double* qx;             /**< Q x (p). */
  double* rhs;            /**< Newton right-hand side, later the final gradient (p). */
  double* delta;          /**< Newton direction (p). */
  double* q;              /**< Prior precision Q (p x p). */
  double* lq;             /**< Cholesky factor of Q (p x p). */
  double* a;              /**< Negative Hessian (p x p). */
} inla_workspace;

/** @brief Conditional mode, Hessian factor and log posterior at one theta (InnerFit + LaplaceEval). */
typedef struct inla_eval {
  int     ok;             /**< Whether a finite converged approximation is available. */
  double  log_posterior;  /**< Log prior plus conditional Laplace log evidence. */
  double* mode;           /**< Conditional latent mode (p). */
  double* l;              /**< Cholesky factor of the negative Hessian at the mode (p x p). */
  double  log_joint;      /**< Log likelihood minus latent prior quadratic at the mode. */
  size_t  iterations;     /**< Accepted Newton updates. */
  double  gradient_inf;   /**< Final absolute score infinity norm. */
} inla_eval;

/** @brief Borrowed model inputs shared by every evaluation. */
typedef struct inla_model {
  datamunge_cmat_f64                    d;          /**< n x p design. */
  const double*                         y;          /**< n responses. */
  const datamunge_bayes_INLALikelihood* likelihood; /**< Observation likelihood. */
  const datamunge_bayes_INLAPrecision*  precision;  /**< Precision builder. */
  const datamunge_bayes_INLAScalar*     log_prior;  /**< Log hyperprior (NULL: constant zero). */
  const datamunge_bayes_INLAOptions*    options;    /**< Newton controls. */
  size_t                                theta_dim;  /**< Hyperparameter count. */
  inla_workspace                        ws;         /**< Scratch buffers. */
} inla_model;

/** @brief Element (i, j) of a strided view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief out = D x (row by row, left to right). */
static void design_times(datamunge_cmat_f64 d, const double* x, double* out) {
  for (size_t i = 0; i < d.rows; ++i) {
    double s = 0.0;
    for (size_t j = 0; j < d.cols; ++j)
      s += at(d, i, j) * x[j];
    out[i] = s;
  }
}

/** @brief Twice the sum of the log diagonal of a p x p factor. */
static double log_det_from_chol(const double* l, size_t p) {
  double s = 0.0;
  for (size_t i = 0; i < p; ++i)
    s += 2.0 * log(l[i * p + i]);
  return s;
}

/** @brief Unnormalized conditional log posterior at (xv, etav); -inf on a nonfinite predictor. */
static datamunge_status log_joint(inla_model* m, const double* xv, const double* etav, const double* theta,
                                  double* out) {
  const size_t p    = m->d.cols;
  const double* q   = m->ws.q;
  double        quad = 0.0;
  for (size_t j = 0; j < p; ++j) {
    double s = 0.0;
    for (size_t k = 0; k < p; ++k)
      s += q[j * p + k] * xv[k];
    quad += xv[j] * s;
  }
  double ll = 0.0;
  for (size_t i = 0; i < m->d.rows; ++i) {
    if (!isfinite(etav[i])) {
      *out = -INFINITY;
      return DATAMUNGE_OK;
    }
    datamunge_bayes_INLALikelihoodPoint pt = {0.0, 0.0, 0.0};
    DATAMUNGE_TRY(m->likelihood->evaluate(m->likelihood->self, m->y[i], etav[i], theta, m->theta_dim, &pt));
    ll += pt.log_density;
  }
  *out = -0.5 * quad + ll;
  return DATAMUNGE_OK;
}

/** @brief a = Q + D' diag(curvature) D (skipping zero terms). */
static void build_a(inla_model* m, const double* curvature) {
  const size_t p = m->d.cols;
  double*      a = m->ws.a;
  memcpy(a, m->ws.q, p * p * sizeof(double));
  for (size_t i = 0; i < m->d.rows; ++i) {
    const double c = curvature[i];
    if (c == 0.0)
      continue;
    for (size_t j = 0; j < p; ++j) {
      const double dij = at(m->d, i, j) * c;
      if (dij == 0.0)
        continue;
      for (size_t k = 0; k < p; ++k)
        a[j * p + k] += dij * at(m->d, i, k);
    }
  }
}

/** @brief Cholesky factor of the p x p matrix @p src into the zeroed @p l. */
static datamunge_status factor(const double* src, double* l, size_t p, int* ok) {
  memset(l, 0, p * p * sizeof(double));
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(src, p, p), datamunge_mat_f64_of(l, p, p), ok);
}

/** @brief Whether a likelihood point is finite with nonnegative curvature. */
static int usable_point(const datamunge_bayes_INLALikelihoodPoint* pt) {
  return isfinite(pt->log_density) && isfinite(pt->score) && isfinite(pt->curvature) && !(pt->curvature < 0);
}

/** @brief Safeguarded Newton mode of the concave latent log posterior at Q = ws.q.
 *  Sets fit->ok (0 on exhaustion or invalid evaluations); fails only for callback/memory errors. */
static datamunge_status newton_mode(inla_model* m, const double* theta, inla_eval* fit) {
  const size_t    n_obs    = m->d.rows;
  const size_t    n_latent = m->d.cols;
  inla_workspace* ws       = &m->ws;
  double*         x        = ws->x;
  double*         eta      = ws->eta;

  for (size_t j = 0; j < n_latent; ++j)
    x[j] = 0.0;
  design_times(m->d, x, eta);

  fit->ok           = 0;
  fit->iterations   = 0;
  fit->gradient_inf = 0;
  double cur_lj     = 0.0;
  DATAMUNGE_TRY(log_joint(m, x, eta, theta, &cur_lj));
  if (!isfinite(cur_lj))
    return DATAMUNGE_OK;
  int converged = 0;

  for (size_t iter = 0; iter < m->options->newton_max_iterations; ++iter) {
    for (size_t i = 0; i < n_obs; ++i) {
      datamunge_bayes_INLALikelihoodPoint pt = {0.0, 0.0, 0.0};
      DATAMUNGE_TRY(m->likelihood->evaluate(m->likelihood->self, m->y[i], eta[i], theta, m->theta_dim, &pt));
      if (!usable_point(&pt))
        return DATAMUNGE_OK;
      ws->score[i]     = pt.score;
      ws->curvature[i] = pt.curvature;
    }

    build_a(m, ws->curvature);

    for (size_t j = 0; j < n_latent; ++j) {
      double s = 0.0;
      for (size_t k = 0; k < n_latent; ++k)
        s += ws->q[j * n_latent + k] * x[k];
      ws->qx[j] = s;
    }
    for (size_t j = 0; j < n_latent; ++j)
      ws->rhs[j] = 0.0;
    for (size_t i = 0; i < n_obs; ++i) {
      const double si = ws->score[i];
      if (si == 0.0)
        continue;
      for (size_t j = 0; j < n_latent; ++j)
        ws->rhs[j] += at(m->d, i, j) * si;
    }
    for (size_t j = 0; j < n_latent; ++j)
      ws->rhs[j] -= ws->qx[j];

    int ok = 0;
    DATAMUNGE_TRY(factor(ws->a, fit->l, n_latent, &ok));
    if (!ok)
      return DATAMUNGE_OK;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(
        datamunge_cmat_f64_of(fit->l, n_latent, n_latent), 1, datamunge_cvec_f64_of(ws->rhs, n_latent),
        datamunge_vec_f64_of(ws->delta, n_latent)));

    double step_scale = 1.0;
    double new_lj     = cur_lj;
    int    accepted   = 0;
    for (int half = 0; half < 30; ++half) {
      for (size_t j = 0; j < n_latent; ++j)
        ws->x_new[j] = x[j] + step_scale * ws->delta[j];
      design_times(m->d, ws->x_new, ws->eta_new);
      DATAMUNGE_TRY(log_joint(m, ws->x_new, ws->eta_new, theta, &new_lj));
      if (isfinite(new_lj) && new_lj >= cur_lj - 1e-12 * (1 + fabs(cur_lj))) {
        accepted = 1;
        break;
      }
      step_scale *= 0.5;
    }

    if (!accepted)
      return DATAMUNGE_OK;
    double proposed_norm = 0, x_norm = 0;
    for (size_t j = 0; j < n_latent; ++j) {
      proposed_norm = max_d(proposed_norm, fabs(ws->delta[j]));
      x_norm        = max_d(x_norm, fabs(ws->x_new[j]));
    }

    memcpy(x, ws->x_new, n_latent * sizeof(double));
    memcpy(eta, ws->eta_new, n_obs * sizeof(double));
    cur_lj          = new_lj;
    fit->iterations = iter + 1;
    if (proposed_norm < m->options->newton_tolerance * (1 + x_norm)) {
      converged = 1;
      break;
    }
  }

  if (!converged)
    return DATAMUNGE_OK;
  double* final_gradient = ws->rhs;
  for (size_t j = 0; j < n_latent; ++j)
    final_gradient[j] = 0;
  for (size_t i = 0; i < n_obs; ++i) {
    datamunge_bayes_INLALikelihoodPoint pt = {0.0, 0.0, 0.0};
    DATAMUNGE_TRY(m->likelihood->evaluate(m->likelihood->self, m->y[i], eta[i], theta, m->theta_dim, &pt));
    if (!usable_point(&pt))
      return DATAMUNGE_OK;
    ws->curvature[i] = pt.curvature;
    for (size_t j = 0; j < n_latent; ++j)
      final_gradient[j] += at(m->d, i, j) * pt.score;
  }
  for (size_t j = 0; j < n_latent; ++j) {
    double s = 0.0;
    for (size_t k = 0; k < n_latent; ++k)
      s += ws->q[j * n_latent + k] * x[k];
    ws->qx[j] = s;
  }
  for (size_t j = 0; j < n_latent; ++j)
    fit->gradient_inf = max_d(fit->gradient_inf, fabs(final_gradient[j] - ws->qx[j]));
  build_a(m, ws->curvature);
  int ok = 0;
  DATAMUNGE_TRY(factor(ws->a, fit->l, n_latent, &ok));
  if (!ok)
    return DATAMUNGE_OK;

  fit->ok = 1;
  memcpy(fit->mode, x, n_latent * sizeof(double));
  fit->log_joint = cur_lj;
  return DATAMUNGE_OK;
}

/** @brief Laplace evaluation at @p theta: ev->ok is 0 for an excluded prior, an unusable
 *         precision or an unconverged Newton fit. Fails only for callback/memory errors. */
static datamunge_status evaluate_laplace(inla_model* m, const double* theta, inla_eval* ev) {
  const size_t p = m->d.cols;
  ev->ok         = 0;
  double lp      = 0.0;
  if (m->log_prior)
    DATAMUNGE_TRY(m->log_prior->evaluate(m->log_prior->self, theta, m->theta_dim, &lp));
  if (!isfinite(lp))
    return DATAMUNGE_OK;
  /* A failed precision builder only excludes this point (the C++ code caught every exception). */
  if (m->precision->evaluate(m->precision->self, theta, m->theta_dim, m->ws.q, p) != DATAMUNGE_OK)
    return DATAMUNGE_OK;
  const double* q = m->ws.q;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j) {
      const double qij = q[i * p + j], qji = q[j * p + i];
      /* std::max({1., |qij|, |qji|}): the first largest. */
      double scale = 1.;
      if (scale < fabs(qij))
        scale = fabs(qij);
      if (scale < fabs(qji))
        scale = fabs(qji);
      if (!isfinite(qij) || fabs(qij - qji) > 1e-12 * scale)
        return DATAMUNGE_OK;
    }
  int ok = 0;
  DATAMUNGE_TRY(factor(q, m->ws.lq, p, &ok));
  if (!ok)
    return DATAMUNGE_OK;

  DATAMUNGE_TRY(newton_mode(m, theta, ev));
  if (!ev->ok)
    return DATAMUNGE_OK;
  ev->log_posterior = lp + 0.5 * log_det_from_chol(m->ws.lq, p) + ev->log_joint - 0.5 * log_det_from_chol(ev->l, p);
  return DATAMUNGE_OK;
}

/** @brief Allocates the workspace of an n x p model; returns 0 on allocation failure. */
static int workspace_init(inla_workspace* ws, size_t n, size_t p) {
  memset(ws, 0, sizeof *ws);
  ws->x         = (double*)datamunge_calloc(p, sizeof(double));
  ws->eta       = (double*)datamunge_calloc(n, sizeof(double));
  ws->x_new     = (double*)datamunge_calloc(p, sizeof(double));
  ws->eta_new   = (double*)datamunge_calloc(n, sizeof(double));
  ws->score     = (double*)datamunge_calloc(n, sizeof(double));
  ws->curvature = (double*)datamunge_calloc(n, sizeof(double));
  ws->qx        = (double*)datamunge_calloc(p, sizeof(double));
  ws->rhs       = (double*)datamunge_calloc(p, sizeof(double));
  ws->delta     = (double*)datamunge_calloc(p, sizeof(double));
  ws->q         = (double*)datamunge_calloc(p * p, sizeof(double));
  ws->lq        = (double*)datamunge_calloc(p * p, sizeof(double));
  ws->a         = (double*)datamunge_calloc(p * p, sizeof(double));
  return ws->x && ws->eta && ws->x_new && ws->eta_new && ws->score && ws->curvature && ws->qx && ws->rhs &&
         ws->delta && ws->q && ws->lq && ws->a;
}

/** @brief Releases the workspace buffers. */
static void workspace_free(inla_workspace* ws) {
  datamunge_free(ws->x);
  datamunge_free(ws->eta);
  datamunge_free(ws->x_new);
  datamunge_free(ws->eta_new);
  datamunge_free(ws->score);
  datamunge_free(ws->curvature);
  datamunge_free(ws->qx);
  datamunge_free(ws->rhs);
  datamunge_free(ws->delta);
  datamunge_free(ws->q);
  datamunge_free(ws->lq);
  datamunge_free(ws->a);
}

/** @brief Allocates the mode and factor buffers of an evaluation; returns 0 on failure. */
static int eval_init(inla_eval* ev, size_t p) {
  memset(ev, 0, sizeof *ev);
  ev->mode = (double*)datamunge_calloc(p, sizeof(double));
  ev->l    = (double*)datamunge_calloc(p * p, sizeof(double));
  return ev->mode && ev->l;
}

/** @brief Releases an evaluation's buffers. */
static void eval_free(inla_eval* ev) {
  datamunge_free(ev->mode);
  datamunge_free(ev->l);
}

/** @brief Context of the DE objective. */
typedef struct inla_objective {
  inla_model* model; /**< Model. */
  inla_eval*  eval;  /**< Scratch evaluation. */
} inla_objective;

/** @brief Differential-evolution objective: negative log hyperposterior, max/4 for unusable fits. */
static datamunge_status objective_evaluate(void* self, const double* theta, size_t n, double* value) {
  inla_objective* o = (inla_objective*)self;
  (void)n;
  DATAMUNGE_TRY(evaluate_laplace(o->model, theta, o->eval));
  if (!o->eval->ok || !isfinite(o->eval->log_posterior))
    *value = DBL_MAX / 4.0;
  else
    *value = -o->eval->log_posterior; /* DifferentialEvolution minimizes */
  return DATAMUNGE_OK;
}

/** @brief Finite-difference objective of the hyper-Hessian: -log posterior or NaN. */
static datamunge_status hess_f(inla_model* m, inla_eval* ev, const double* th, double* out) {
  DATAMUNGE_TRY(evaluate_laplace(m, th, ev));
  *out = ev->ok && isfinite(ev->log_posterior) ? -ev->log_posterior : NAN;
  return DATAMUNGE_OK;
}

/** @brief Grows a buffer to hold at least @p need elements of @p elem bytes (doubling). */
static int grow(void** buf, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap)
    return 1;
  size_t c = *cap ? *cap : 8;
  while (c < need)
    c *= 2;
  if (c > SIZE_MAX / elem)
    return 0;
  void* nb = datamunge_realloc(*buf, c * elem);
  if (!nb)
    return 0;
  *buf = nb;
  *cap = c;
  return 1;
}

/** @brief Retained grid points (growable arrays). */
typedef struct inla_grid {
  size_t  count;         /**< Retained points K. */
  double* theta;         /**< K x theta_dim. */
  double* means;         /**< K x p. */
  double* covs;          /**< K x p x p. */
  double* log_post;      /**< K. */
  size_t* iterations;    /**< K. */
  double* grad_inf;      /**< K. */
  double* cell_volumes;  /**< K. */
  unsigned char* edge;   /**< K. */
  size_t  cap_theta, cap_means, cap_covs, cap_log_post, cap_iterations, cap_grad_inf, cap_cell, cap_edge; /**< Capacities. */
} inla_grid;

/** @brief Releases the grid arrays. */
static void grid_free(inla_grid* g) {
  datamunge_free(g->theta);
  datamunge_free(g->means);
  datamunge_free(g->covs);
  datamunge_free(g->log_post);
  datamunge_free(g->iterations);
  datamunge_free(g->grad_inf);
  datamunge_free(g->cell_volumes);
  datamunge_free(g->edge);
}

/** @brief Appends a usable evaluation (its covariance is the inverse of its Hessian). */
static datamunge_status grid_push(inla_grid* g, const double* th, size_t dim, const inla_eval* ev, size_t p,
                                  const double* identity, int edge, double volume) {
  const size_t k = g->count, need = k + 1;
  if (!grow((void**)&g->theta, &g->cap_theta, need * dim, sizeof(double)) ||
      !grow((void**)&g->means, &g->cap_means, need * p, sizeof(double)) ||
      !grow((void**)&g->covs, &g->cap_covs, need * p * p, sizeof(double)) ||
      !grow((void**)&g->log_post, &g->cap_log_post, need, sizeof(double)) ||
      !grow((void**)&g->iterations, &g->cap_iterations, need, sizeof(size_t)) ||
      !grow((void**)&g->grad_inf, &g->cap_grad_inf, need, sizeof(double)) ||
      !grow((void**)&g->cell_volumes, &g->cap_cell, need, sizeof(double)) ||
      !grow((void**)&g->edge, &g->cap_edge, need, 1))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memcpy(g->theta + k * dim, th, dim * sizeof(double));
  memcpy(g->means + k * p, ev->mode, p * sizeof(double));
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(
      datamunge_cmat_f64_of(ev->l, p, p), 1, datamunge_cmat_f64_of(identity, p, p),
      datamunge_mat_f64_of(g->covs + k * p * p, p, p)));
  g->log_post[k]     = ev->log_posterior;
  g->iterations[k]   = ev->iterations;
  g->grad_inf[k]     = ev->gradient_inf;
  g->cell_volumes[k] = volume;
  g->edge[k]         = (unsigned char)(edge != 0);
  g->count           = need;
  return DATAMUNGE_OK;
}

datamunge_bayes_INLAOptions datamunge_bayes_INLAOptions_default(void) {
  datamunge_bayes_INLAOptions o;
  o.strategy              = DATAMUNGE_BAYES_INLA_GRID;
  o.newton_max_iterations = 100;
  o.newton_tolerance      = 1e-8;
  o.grid_points_per_dim   = 7;
  o.grid_span             = 4;
  o.mode_population_size  = 40;
  o.mode_max_generations  = 200;
  o.seed                  = 42;
  return o;
}

datamunge_status datamunge_bayes_INLAOptions_validate(const datamunge_bayes_INLAOptions* o) {
  if (!o)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA: invalid numerical controls");
  if (o->strategy != DATAMUNGE_BAYES_INLA_GRID && o->strategy != DATAMUNGE_BAYES_INLA_EMPIRICAL_BAYES)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA: invalid strategy");
  if (!o->newton_max_iterations || !isfinite(o->newton_tolerance) || o->newton_tolerance <= 0 ||
      o->mode_population_size < 4 || !o->mode_max_generations || !isfinite(o->grid_span) || o->grid_span <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA: invalid numerical controls");
  if (o->strategy == DATAMUNGE_BAYES_INLA_GRID && (o->grid_points_per_dim < 3 || o->grid_points_per_dim % 2 == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA: grid points must be odd and at least three");
  return DATAMUNGE_OK;
}

/** @brief Everything datamunge_bayes_INLA_fit owns while it runs. */
typedef struct inla_fit_state {
  inla_model m;          /**< Model and workspace. */
  inla_eval  mode_ev;    /**< Evaluation at the mode. */
  inla_eval  ev;         /**< Scratch evaluation. */
  inla_grid  grid;       /**< Retained points. */
  double*    theta_mode; /**< Selected mode. */
  double*    plus;       /**< Probe point. */
  double*    minus;      /**< Probe point. */
  double*    th;         /**< Grid/probe point. */
  double*    h;          /**< Probe steps. */
  double*    direction;  /**< Probe directions (-1, 0, 1). */
  double*    neg_hess;   /**< theta_dim x theta_dim hyper-Hessian. */
  double*    hess_l;     /**< Its Cholesky factor. */
  double*    sigma;      /**< Hyper-covariance. */
  double*    eig_values; /**< Its eigenvalues. */
  double*    eig_vectors;/**< Its eigenvectors (columns). */
  double*    identity_t; /**< theta_dim identity. */
  double*    identity_p; /**< p identity. */
  long*      idx;        /**< Grid odometer. */
  double*    weights;    /**< Normalized weights (K). */
  double*    raw;        /**< Raw weights (K). */
  double*    latent_var; /**< Total latent variances (p). */
  double*    theta_var;  /**< Theta variances. */
} inla_fit_state;

/** @brief Releases the fit state. */
static void fit_state_free(inla_fit_state* s) {
  workspace_free(&s->m.ws);
  eval_free(&s->mode_ev);
  eval_free(&s->ev);
  grid_free(&s->grid);
  datamunge_free(s->theta_mode);
  datamunge_free(s->plus);
  datamunge_free(s->minus);
  datamunge_free(s->th);
  datamunge_free(s->h);
  datamunge_free(s->direction);
  datamunge_free(s->neg_hess);
  datamunge_free(s->hess_l);
  datamunge_free(s->sigma);
  datamunge_free(s->eig_values);
  datamunge_free(s->eig_vectors);
  datamunge_free(s->identity_t);
  datamunge_free(s->identity_p);
  datamunge_free(s->idx);
  datamunge_free(s->weights);
  datamunge_free(s->raw);
  datamunge_free(s->latent_var);
  datamunge_free(s->theta_var);
}

/** @brief Allocates @p n zeroed doubles into @p *p; returns 0 on failure. */
static int alloc_d(double** p, size_t n) {
  *p = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  return *p != NULL;
}

/** @brief Builds the finite-difference hyper-Hessian, the grid covariance and the retained grid. */
static datamunge_status integrate_grid(inla_fit_state* s, const double* theta_lower, const double* theta_upper,
                                       double* cell_volume_out, int* fallback_out, size_t* skipped_out) {
  inla_model*  m         = &s->m;
  const size_t theta_dim = m->theta_dim;
  const size_t n_latent  = m->d.cols;
  const size_t points    = m->options->grid_points_per_dim;
  const double* theta_mode = s->theta_mode;
  double*      h = s->h;
  double*      direction = s->direction;
  double*      nh = s->neg_hess;
  size_t       skipped = 0;

  for (size_t d = 0; d < theta_dim; ++d) {
    h[d] = min_d(1e-3, .2 * (theta_upper[d] - theta_lower[d]));
    direction[d] = 0;
    if (theta_mode[d] - h[d] < theta_lower[d])
      direction[d] = 1;
    else if (theta_mode[d] + h[d] > theta_upper[d])
      direction[d] = -1;
  }
  double f0 = 0;
  DATAMUNGE_TRY(hess_f(m, &s->ev, theta_mode, &f0));
  for (size_t i = 0; i < theta_dim; ++i) {
    memcpy(s->plus, theta_mode, theta_dim * sizeof(double));
    memcpy(s->minus, theta_mode, theta_dim * sizeof(double));
    double fp = 0, fm = 0;
    if (direction[i] == 0) {
      s->plus[i] += h[i];
      s->minus[i] -= h[i];
      DATAMUNGE_TRY(hess_f(m, &s->ev, s->plus, &fp));
      DATAMUNGE_TRY(hess_f(m, &s->ev, s->minus, &fm));
      nh[i * theta_dim + i] = (fp - 2 * f0 + fm) / (h[i] * h[i]);
    } else {
      s->plus[i] += direction[i] * h[i];
      s->minus[i] += direction[i] * 2 * h[i];
      DATAMUNGE_TRY(hess_f(m, &s->ev, s->plus, &fp));
      DATAMUNGE_TRY(hess_f(m, &s->ev, s->minus, &fm));
      nh[i * theta_dim + i] = (f0 - 2 * fp + fm) / (h[i] * h[i]);
    }
    for (size_t j = 0; j < i; ++j) {
      double       sum = 0;
      const double si = direction[i] == 0 ? 1 : direction[i], sj = direction[j] == 0 ? 1 : direction[j];
      const double ai = direction[i] == 0 ? -1 : 0, aj = direction[j] == 0 ? -1 : 0;
      for (int ii = 0; ii < 2; ++ii)
        for (int jj = 0; jj < 2; ++jj) {
          memcpy(s->th, theta_mode, theta_dim * sizeof(double));
          s->th[i] += (ii ? si : ai) * h[i];
          s->th[j] += (jj ? sj : aj) * h[j];
          double fv = 0;
          DATAMUNGE_TRY(hess_f(m, &s->ev, s->th, &fv));
          sum += (ii == jj ? 1 : -1) * fv;
        }
      nh[i * theta_dim + j] = nh[j * theta_dim + i] = sum / ((si - ai) * h[i] * (sj - aj) * h[j]);
    }
  }
  int finite_hessian = 1;
  for (size_t i = 0; i < theta_dim * theta_dim; ++i)
    finite_hessian &= isfinite(nh[i]) ? 1 : 0;
  int chol_ok = 0;
  DATAMUNGE_TRY(factor(nh, s->hess_l, theta_dim, &chol_ok));
  for (size_t i = 0; i < theta_dim; ++i)
    s->identity_t[i * theta_dim + i] = 1.0;
  if (chol_ok && finite_hessian) {
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(
        datamunge_cmat_f64_of(s->hess_l, theta_dim, theta_dim), 1,
        datamunge_cmat_f64_of(s->identity_t, theta_dim, theta_dim),
        datamunge_mat_f64_of(s->sigma, theta_dim, theta_dim)));
  } else {
    /* Explicit fallback: one quarter of each box width per coordinate. */
    *fallback_out = 1;
    for (size_t i = 0; i < theta_dim; ++i) {
      const double width = (theta_upper[i] - theta_lower[i]) / 4;
      s->sigma[i * theta_dim + i] = width * width;
    }
  }

  DATAMUNGE_TRY(datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(s->sigma, theta_dim, theta_dim), 1e-12, 100,
                                                 s->eig_values,
                                                 datamunge_mat_f64_of(s->eig_vectors, theta_dim, theta_dim)));
  const size_t half    = (points - 1) / 2;
  const double delta_z = half > 0 ? m->options->grid_span / (double)half : 0.0;

  /* A near-zero (or slightly negative, from finite-difference/Jacobi noise) eigenvalue is
   * expected when the mode sits at a variance-component boundary; floor it relative to the
   * largest eigenvalue, or every grid weight collapses to zero through the cell volume. */
  double max_eigenvalue = 0.0;
  for (size_t d = 0; d < theta_dim; ++d)
    max_eigenvalue = max_d(max_eigenvalue, s->eig_values[d]);
  const double min_eigenvalue = max_d(max_eigenvalue * 1e-6, 1e-12);
  for (size_t d = 0; d < theta_dim; ++d)
    s->eig_values[d] = max_d(s->eig_values[d], min_eigenvalue); /* floored */

  double det_l = 1.0;
  for (size_t d = 0; d < theta_dim; ++d)
    det_l *= sqrt(s->eig_values[d]);
  const double cell_volume = pow(delta_z, (double)theta_dim) * det_l;
  *cell_volume_out         = cell_volume;

  size_t total = 1;
  for (size_t d = 0; d < theta_dim; ++d)
    total *= points;
  for (size_t d = 0; d < theta_dim; ++d)
    s->idx[d] = 0;
  for (size_t point = 0; point < total; ++point) {
    int     is_center = 1;
    int     edge      = 0;
    double* th        = s->th;
    memcpy(th, theta_mode, theta_dim * sizeof(double));
    for (size_t d = 0; d < theta_dim; ++d) {
      const long id = s->idx[d];
      if (id != (long)half)
        is_center = 0;
      edge |= id == 0 || id == (long)(points - 1);
      const double z     = (double)(id - (long)half) * delta_z;
      const double scale = sqrt(s->eig_values[d]);
      for (size_t j = 0; j < theta_dim; ++j)
        th[j] += z * scale * s->eig_vectors[j * theta_dim + d];
    }
    /* Advance the odometer (first axis fastest) before any skip. */
    for (size_t d = 0; d < theta_dim; ++d) {
      if (++s->idx[d] < (long)points)
        break;
      s->idx[d] = 0;
    }

    double local_volume = cell_volume;
    if (theta_dim == 1) {
      const double left  = max_d(theta_lower[0], th[0] - .5 * cell_volume);
      const double right = min_d(theta_upper[0], th[0] + .5 * cell_volume);
      if (right <= left) {
        ++skipped;
        continue;
      }
      th[0]        = left / 2 + right / 2;
      local_volume = right - left;
      is_center    = is_center && th[0] == theta_mode[0];
    }
    int inside = 1;
    for (size_t d = 0; d < theta_dim; ++d)
      inside &= th[d] >= theta_lower[d] && th[d] <= theta_upper[d];
    if (!inside) {
      ++skipped;
      continue;
    }
    const inla_eval* ev = &s->mode_ev;
    if (!is_center) {
      DATAMUNGE_TRY(evaluate_laplace(m, th, &s->ev));
      ev = &s->ev;
    }
    /* Skip unusable points: lost definiteness near a boundary, or a numerically degenerate
     * precision whose solve yields Inf/NaN rather than failing outright. */
    if (!ev->ok || !isfinite(ev->log_posterior)) {
      ++skipped;
      continue;
    }
    DATAMUNGE_TRY(grid_push(&s->grid, th, theta_dim, ev, n_latent, s->identity_p, edge, local_volume));
  }
  *skipped_out = skipped;
  if (s->grid.count == 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "INLA::fit: every grid point around the theta mode was unusable");
  return DATAMUNGE_OK;
}

/** @brief Body of datamunge_bayes_INLA_fit after argument validation. */
static datamunge_status fit_body(inla_fit_state* s, const double* theta_lower, const double* theta_upper,
                                 const double* theta_init, size_t requested, datamunge_bayes_INLAResult* out) {
  inla_model*  m         = &s->m;
  const size_t theta_dim = m->theta_dim;
  const size_t n_latent  = m->d.cols;
  const size_t td2       = theta_dim * theta_dim;
  if (!workspace_init(&m->ws, m->d.rows, n_latent) || !eval_init(&s->mode_ev, n_latent) ||
      !eval_init(&s->ev, n_latent) || !alloc_d(&s->theta_mode, theta_dim) || !alloc_d(&s->plus, theta_dim) ||
      !alloc_d(&s->minus, theta_dim) || !alloc_d(&s->th, theta_dim) || !alloc_d(&s->h, theta_dim) ||
      !alloc_d(&s->direction, theta_dim) || !alloc_d(&s->identity_p, n_latent * n_latent) ||
      !alloc_d(&s->latent_var, n_latent) || !alloc_d(&s->theta_var, theta_dim))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n_latent; ++i)
    s->identity_p[i * n_latent + i] = 1.0;

  memcpy(s->theta_mode, theta_init, theta_dim * sizeof(double));
  datamunge_optim_DEOptions de = datamunge_optim_DEOptions_default();
  de.population_size           = m->options->mode_population_size;
  de.max_generations           = m->options->mode_max_generations;
  de.seed                      = m->options->seed;
  inla_objective                    objective = {m, &s->ev};
  const datamunge_optim_ArbitraryFunction fn = {&objective, &objective_evaluate};
  double                            de_value  = 0.0;
  DATAMUNGE_TRY(datamunge_optim_DifferentialEvolution_optimize(&de, &fn, s->theta_mode, theta_dim, theta_lower,
                                                               theta_dim, theta_upper, theta_dim, &de_value));

  DATAMUNGE_TRY(evaluate_laplace(m, s->theta_mode, &s->mode_ev));
  if (!s->mode_ev.ok || !isfinite(s->mode_ev.log_posterior))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "INLA::fit: failed to evaluate the Laplace approximation at the mode of theta");

  double cell_volume         = 1.0;
  int    covariance_fallback = 0;
  size_t skipped             = 0;
  const int grid             = m->options->strategy == DATAMUNGE_BAYES_INLA_GRID;
  if (!grid) {
    DATAMUNGE_TRY(grid_push(&s->grid, s->theta_mode, theta_dim, &s->mode_ev, n_latent, s->identity_p, 0, 1));
  } else {
    if (!alloc_d(&s->neg_hess, td2) || !alloc_d(&s->hess_l, td2) || !alloc_d(&s->sigma, td2) ||
        !alloc_d(&s->eig_values, theta_dim) || !alloc_d(&s->eig_vectors, td2) || !alloc_d(&s->identity_t, td2) ||
        !(s->idx = (long*)datamunge_calloc(theta_dim, sizeof(long))))
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    DATAMUNGE_TRY(integrate_grid(s, theta_lower, theta_upper, &cell_volume, &covariance_fallback, &skipped));
  }

  inla_grid*   g = &s->grid;
  const size_t K = g->count;
  if (!alloc_d(&s->raw, K) || !alloc_d(&s->weights, K))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double max_lp = -INFINITY;
  for (size_t k = 0; k < K; ++k)
    max_lp = max_d(max_lp, g->log_post[k]);
  double sum_raw = 0.0;
  for (size_t k = 0; k < K; ++k) {
    s->raw[k] = exp(g->log_post[k] - max_lp) * (g->cell_volumes[k] / cell_volume);
    sum_raw += s->raw[k];
  }
  for (size_t k = 0; k < K; ++k)
    s->weights[k] = s->raw[k] / sum_raw;

  datamunge_bayes_INLAResult r;
  memset(&r, 0, sizeof r);
  r.latent_dim = n_latent;
  r.theta_dim  = theta_dim;
  r.grid_size  = K;
  if (!alloc_d(&r.latent_mean, n_latent) || !alloc_d(&r.latent_sd, n_latent) || !alloc_d(&r.theta_mean, theta_dim) ||
      !alloc_d(&r.theta_sd, theta_dim) || !alloc_d(&r.theta_mode, theta_dim) ||
      !alloc_d(&r.latent_covariance, n_latent * n_latent) || !alloc_d(&r.latent_within_variance, n_latent) ||
      !alloc_d(&r.latent_between_variance, n_latent)) {
    datamunge_bayes_INLAResult_free(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  r.log_marginal_likelihood  = grid ? max_lp + log(sum_raw) + log(cell_volume) : NAN;
  memcpy(r.theta_mode, s->theta_mode, theta_dim * sizeof(double));
  r.log_posterior_at_mode    = s->mode_ev.log_posterior;
  r.grid_cell_volume         = cell_volume;
  r.grid_covariance_fallback = covariance_fallback;
  r.grid_requested_points    = requested;
  r.grid_skipped_points      = skipped;
  r.grid_edge_mass           = 0;
  for (size_t k = 0; k < K; ++k)
    if (g->edge[k])
      r.grid_edge_mass += s->weights[k];

  for (size_t k = 0; k < K; ++k)
    for (size_t j = 0; j < n_latent; ++j)
      r.latent_mean[j] += s->weights[k] * g->means[k * n_latent + j];

  for (size_t k = 0; k < K; ++k) {
    const double* hinv = g->covs + k * n_latent * n_latent;
    const double* mode = g->means + k * n_latent;
    const double  w    = s->weights[k];
    for (size_t j = 0; j < n_latent; ++j) {
      const double diff  = mode[j] - r.latent_mean[j];
      const double hjj   = hinv[j * n_latent + j];
      s->latent_var[j] += w * (hjj + diff * diff);
      r.latent_within_variance[j] += w * hjj;
      r.latent_between_variance[j] += w * diff * diff;
      for (size_t l = 0; l < n_latent; ++l)
        r.latent_covariance[j * n_latent + l] +=
            w * (hinv[j * n_latent + l] + diff * (mode[l] - r.latent_mean[l]));
    }
  }
  for (size_t j = 0; j < n_latent; ++j)
    r.latent_sd[j] = sqrt(max_d(0.0, s->latent_var[j]));

  for (size_t k = 0; k < K; ++k)
    for (size_t d = 0; d < theta_dim; ++d)
      r.theta_mean[d] += s->weights[k] * g->theta[k * theta_dim + d];
  for (size_t k = 0; k < K; ++k)
    for (size_t d = 0; d < theta_dim; ++d) {
      const double diff = g->theta[k * theta_dim + d] - r.theta_mean[d];
      s->theta_var[d] += s->weights[k] * diff * diff;
    }
  for (size_t d = 0; d < theta_dim; ++d)
    r.theta_sd[d] = sqrt(max_d(0.0, s->theta_var[d]));

  /* Hand the retained arrays over to the result. */
  r.theta_grid               = g->theta;
  r.theta_grid_weights       = s->weights;
  r.theta_log_posterior      = g->log_post;
  r.conditional_means        = g->means;
  r.conditional_covariances  = g->covs;
  r.conditional_iterations   = g->iterations;
  r.conditional_gradient_inf = g->grad_inf;
  r.theta_grid_cell_volumes  = g->cell_volumes;
  g->theta = g->means = g->covs = g->log_post = g->grad_inf = g->cell_volumes = NULL;
  g->iterations = NULL;
  s->weights    = NULL;
  *out          = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_INLA_fit(const datamunge_bayes_INLAOptions*    options,
                                          datamunge_cmat_f64                    design,
                                          const double*                         y,
                                          size_t                                y_size,
                                          const datamunge_bayes_INLALikelihood* likelihood,
                                          const datamunge_bayes_INLAPrecision*  precision,
                                          const datamunge_bayes_INLAScalar*     log_prior,
                                          const double*                         theta_lower,
                                          size_t                                lower_size,
                                          const double*                         theta_upper,
                                          size_t                                upper_size,
                                          const double*                         theta_init,
                                          size_t                                theta_dim,
                                          datamunge_bayes_INLAResult*           out) {
  DATAMUNGE_TRY(datamunge_bayes_INLAOptions_validate(options));
  if (design.rows == 0 || design.cols == 0 || !likelihood || !likelihood->evaluate || !precision ||
      !precision->evaluate || !log_prior || !log_prior->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: nonempty model and callbacks required");
  for (size_t i = 0; i < design.rows; ++i)
    for (size_t j = 0; j < design.cols; ++j)
      if (!isfinite(at(design, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: nonfinite design");
  for (size_t i = 0; i < y_size; ++i)
    if (!isfinite(y[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: nonfinite response");
  if (design.rows != y_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: design row count must match y size");
  if (theta_dim == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: theta_init must be non-empty");
  if (lower_size != theta_dim || upper_size != theta_dim)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "INLA::fit: theta_lower/theta_upper must match theta_init's size");
  const int grid = options->strategy == DATAMUNGE_BAYES_INLA_GRID;
  if (grid && theta_dim > INLA_MAX_GRID_THETA_DIM)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "INLA::fit: theta_dim (%zu) exceeds the practical grid-integration limit (%zu); use "
                           "INLAIntegrationStrategy::EmpiricalBayes for higher-dimensional theta",
                           theta_dim, INLA_MAX_GRID_THETA_DIM);
  size_t requested = 1;
  for (size_t d = 0; d < theta_dim; ++d) {
    if (!isfinite(theta_lower[d]) || !isfinite(theta_upper[d]) || !isfinite(theta_init[d]) ||
        theta_lower[d] >= theta_upper[d] || theta_init[d] < theta_lower[d] || theta_init[d] > theta_upper[d])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: invalid hyperparameter box/initial value");
    if (grid) {
      if (options->grid_points_per_dim > 1000000 / requested)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::fit: grid exceeds one million points");
      requested *= options->grid_points_per_dim;
    }
  }

  inla_fit_state s;
  memset(&s, 0, sizeof s);
  s.m.d          = design;
  s.m.y          = y;
  s.m.likelihood = likelihood;
  s.m.precision  = precision;
  s.m.log_prior  = log_prior;
  s.m.options    = options;
  s.m.theta_dim  = theta_dim;
  const datamunge_status st = fit_body(&s, theta_lower, theta_upper, theta_init, requested, out);
  fit_state_free(&s);
  return st;
}

/** @brief Precision callback over a fixed borrowed matrix (INLA::conditional). */
static datamunge_status fixed_precision(void* self, const double* theta, size_t theta_dim, double* q, size_t p) {
  const datamunge_cmat_f64* m = (const datamunge_cmat_f64*)self;
  (void)theta;
  (void)theta_dim;
  if (m->rows != m->cols || m->rows != p)
    return DATAMUNGE_INVALID_ARGUMENT;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j)
      q[i * p + j] = at(*m, i, j);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_INLA_conditional(const datamunge_bayes_INLAOptions*    options,
                                                  datamunge_cmat_f64                    design,
                                                  const double*                         y,
                                                  size_t                                y_size,
                                                  const datamunge_bayes_INLALikelihood* likelihood,
                                                  datamunge_cmat_f64                    precision,
                                                  const double*                         theta,
                                                  size_t                                theta_dim,
                                                  datamunge_bayes_INLAConditional*      out) {
  DATAMUNGE_TRY(datamunge_bayes_INLAOptions_validate(options));
  if (design.rows == 0 || design.cols == 0 || design.rows != y_size || !likelihood || !likelihood->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "INLA::conditional: nonempty aligned design and likelihood required");
  for (size_t i = 0; i < design.rows; ++i)
    for (size_t j = 0; j < design.cols; ++j)
      if (!isfinite(at(design, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::conditional: nonfinite design");
  for (size_t i = 0; i < y_size; ++i)
    if (!isfinite(y[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::conditional: nonfinite response");
  for (size_t i = 0; i < theta_dim; ++i)
    if (!isfinite(theta[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA::conditional: nonfinite theta");

  const size_t                        p    = design.cols;
  const datamunge_bayes_INLAPrecision prec = {&precision, &fixed_precision};
  inla_model                          m;
  memset(&m, 0, sizeof m);
  m.d          = design;
  m.y          = y;
  m.likelihood = likelihood;
  m.precision  = &prec;
  m.log_prior  = NULL;
  m.options    = options;
  m.theta_dim  = theta_dim;
  inla_eval              ev;
  memset(&ev, 0, sizeof ev);
  datamunge_status       st  = DATAMUNGE_OK;
  double*                cov = NULL;
  if (!workspace_init(&m.ws, design.rows, p) || !eval_init(&ev, p) ||
      !(cov = (double*)datamunge_calloc(p * p, sizeof(double)))) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  st = evaluate_laplace(&m, theta, &ev);
  if (st != DATAMUNGE_OK)
    goto done;
  if (!ev.ok || !isfinite(ev.log_posterior)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                         "INLA::conditional: invalid precision or failed Newton convergence");
    goto done;
  }
  memset(m.ws.a, 0, p * p * sizeof(double));
  for (size_t i = 0; i < p; ++i)
    m.ws.a[i * p + i] = 1.0; /* identity */
  st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(datamunge_cmat_f64_of(ev.l, p, p), 1,
                                                               datamunge_cmat_f64_of(m.ws.a, p, p),
                                                               datamunge_mat_f64_of(cov, p, p));
  if (st != DATAMUNGE_OK)
    goto done;
  out->latent_dim              = p;
  out->mode                    = ev.mode;
  out->covariance              = cov;
  out->log_marginal_likelihood = ev.log_posterior;
  out->iterations              = ev.iterations;
  out->gradient_inf            = ev.gradient_inf;
  ev.mode                      = NULL;
  cov                          = NULL;
done:
  workspace_free(&m.ws);
  eval_free(&ev);
  datamunge_free(cov);
  return st;
}

void datamunge_bayes_INLAResult_free(datamunge_bayes_INLAResult* r) {
  if (!r)
    return;
  datamunge_free(r->latent_mean);
  datamunge_free(r->latent_sd);
  datamunge_free(r->theta_mean);
  datamunge_free(r->theta_sd);
  datamunge_free(r->theta_grid);
  datamunge_free(r->theta_grid_weights);
  datamunge_free(r->theta_mode);
  datamunge_free(r->theta_log_posterior);
  datamunge_free(r->conditional_means);
  datamunge_free(r->conditional_covariances);
  datamunge_free(r->conditional_iterations);
  datamunge_free(r->conditional_gradient_inf);
  datamunge_free(r->latent_covariance);
  datamunge_free(r->latent_within_variance);
  datamunge_free(r->latent_between_variance);
  datamunge_free(r->theta_grid_cell_volumes);
  memset(r, 0, sizeof *r);
}

void datamunge_bayes_INLAConditional_free(datamunge_bayes_INLAConditional* c) {
  if (!c)
    return;
  datamunge_free(c->mode);
  datamunge_free(c->covariance);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_bayes_inla_gaussian_likelihood_evaluate(void* self, double y, double eta,
                                                                   const double* theta, size_t theta_dim,
                                                                   datamunge_bayes_INLALikelihoodPoint* out) {
  const datamunge_bayes_INLAScalar* sigma_of_theta = (const datamunge_bayes_INLAScalar*)self;
  if (!isfinite(y) || !isfinite(eta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA Gaussian: finite y/eta required");
  if (!sigma_of_theta || !sigma_of_theta->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inla_gaussian_likelihood: sigma callback required");
  double sigma = 0.0;
  DATAMUNGE_TRY(sigma_of_theta->evaluate(sigma_of_theta->self, theta, theta_dim, &sigma));
  if (!isfinite(sigma) || sigma <= 0 || !isfinite(sigma * sigma) || sigma * sigma == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "INLA Gaussian: finite positive representable variance required");
  out->log_density = datamunge_bayes_normal_lpdf(y, eta, sigma);
  out->score       = (y - eta) / (sigma * sigma);
  out->curvature   = 1.0 / (sigma * sigma);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_gaussian_likelihood(const datamunge_bayes_INLAScalar* sigma_of_theta,
                                                          datamunge_bayes_INLALikelihood*   out) {
  if (!sigma_of_theta || !sigma_of_theta->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inla_gaussian_likelihood: sigma callback required");
  out->self     = (void*)sigma_of_theta;
  out->evaluate = &datamunge_bayes_inla_gaussian_likelihood_evaluate;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_binomial_logit_likelihood_evaluate(void* self, double y, double eta,
                                                                         const double* theta, size_t theta_dim,
                                                                         datamunge_bayes_INLALikelihoodPoint* out) {
  (void)self;
  (void)theta;
  (void)theta_dim;
  if ((y != 0 && y != 1) || !isfinite(eta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA Bernoulli: y must be zero or one and eta finite");
  const double p   = eta >= 0 ? 1 / (1 + exp(-eta)) : exp(eta) / (1 + exp(eta));
  out->log_density = y * eta - max_d(eta, 0.) - log1p(exp(-fabs(eta)));
  out->score       = y - p;
  const double e   = exp(-fabs(eta));
  out->curvature   = e / ((1 + e) * (1 + e));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_poisson_log_likelihood_evaluate(void* self, double y, double eta,
                                                                      const double* theta, size_t theta_dim,
                                                                      datamunge_bayes_INLALikelihoodPoint* out) {
  (void)self;
  (void)theta;
  (void)theta_dim;
  if (!isfinite(y) || y < 0 || y != trunc(y) || !isfinite(eta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "INLA Poisson: finite nonnegative integer count and finite eta required");
  const double mu  = exp(eta);
  out->log_density = datamunge_bayes_poisson_log_lpmf(y, eta);
  out->score       = y - mu;
  out->curvature   = mu;
  return DATAMUNGE_OK;
}

datamunge_bayes_INLALikelihood datamunge_bayes_inla_binomial_logit_likelihood(void) {
  datamunge_bayes_INLALikelihood l = {NULL, &datamunge_bayes_inla_binomial_logit_likelihood_evaluate};
  return l;
}

datamunge_bayes_INLALikelihood datamunge_bayes_inla_poisson_log_likelihood(void) {
  datamunge_bayes_INLALikelihood l = {NULL, &datamunge_bayes_inla_poisson_log_likelihood_evaluate};
  return l;
}
