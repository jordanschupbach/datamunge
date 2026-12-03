/** @file inla_mixed_model.c
 *  @brief Numerical core of the INLA mixed model (see inla_mixed_model.h). */
#include <datamunge/stats/inla_mixed_model.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/mixed_model_formula.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

datamunge_stats_INLAMixedModelOptions datamunge_stats_INLAMixedModelOptions_default(void) {
  datamunge_stats_INLAMixedModelOptions o;
  o.family = DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN;
  o.strategy = DATAMUNGE_BAYES_INLA_GRID;
  o.fixed_effect_prior_sd = 1000;
  o.lambda_diag_epsilon = 1e-3;
  o.lambda_bound = 5;
  o.log_sigma_search_radius = 3;
  o.grid_points_per_dim = 7;
  o.grid_span = 4;
  o.mode_population_size = 40;
  o.mode_max_generations = 200;
  o.seed = 42;
  return o;
}

datamunge_status datamunge_stats_INLAMixedModelOptions_validate(const datamunge_stats_INLAMixedModelOptions* o) {
  const double sd = o->fixed_effect_prior_sd;
  if (o->family != DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN && o->family != DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL &&
      o->family != DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: invalid family");
  if (!isfinite(sd) || sd <= 0 || !isfinite(sd * sd) || !isfinite(1 / (sd * sd)) || !isfinite(o->lambda_diag_epsilon) ||
      o->lambda_diag_epsilon <= 0 || !isfinite(o->lambda_bound) || o->lambda_bound <= o->lambda_diag_epsilon ||
      !isfinite(o->log_sigma_search_radius) || o->log_sigma_search_radius <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: invalid prior/bound controls");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_inla_mixed_model_validate_response(int family, const double* y, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i) {
    const double v = y[i];
    if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: nonfinite response");
    if (family == DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL && v != 0 && v != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: Bernoulli outcome must be zero or one");
    if (family == DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON && (v < 0 || v != trunc(v)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: Poisson outcome must be a nonnegative integer");
  }
  return DATAMUNGE_OK;
}

size_t datamunge_stats_inla_mixed_model_lambda_count(size_t q) { return q * (q + 1) / 2; }

/** @brief Fills a q x q row-major matrix view over @p data. */
static datamunge_mat_f64 square(double* data, size_t q) {
  datamunge_mat_f64 m;
  m.data = data;
  m.rows = q;
  m.cols = q;
  m.row_stride = (ptrdiff_t)q;
  m.col_stride = 1;
  return m;
}

static datamunge_cmat_f64 csquare(const double* data, size_t q) {
  datamunge_cmat_f64 m;
  m.data = data;
  m.rows = q;
  m.cols = q;
  m.row_stride = (ptrdiff_t)q;
  m.col_stride = 1;
  return m;
}

/** @brief Precision builder context and its q x q work buffers (lambda, identity, block). */
typedef struct Precision {
  size_t p;             /**< Fixed effects. */
  size_t q;             /**< Random-effect terms per group. */
  size_t num_groups;    /**< Groups. */
  size_t lambda_count;  /**< Packed factor entries. */
  double tau0;          /**< Fixed-effect prior precision. */
  double* work;         /**< 3 q^2 doubles. */
} Precision;

/** @brief Q(theta): tau0 on the fixed-effect diagonal and (Lambda Lambda')^-1 in every group block.
 *         Failures only mark the point unusable, so no error message is set. */
static datamunge_status precision_evaluate(void* self, const double* theta, size_t theta_dim, double* out,
                                           size_t n_latent) {
  const Precision* c = (const Precision*)self;
  const size_t q = c->q, qq = c->q * c->q;
  double* lambda = c->work;
  double* identity = c->work + qq;
  double* block = c->work + 2 * qq;
  size_t i, j, g, a;
  (void)theta_dim;
  for (i = 0; i < n_latent * n_latent; ++i) out[i] = 0.0;
  for (j = 0; j < c->p; ++j) out[j * n_latent + j] = c->tau0;
  if (datamunge_stats_detail_build_lambda(theta, c->lambda_count, q, square(lambda, q)) != DATAMUNGE_OK)
    return DATAMUNGE_RUNTIME_ERROR;
  for (i = 0; i < q; ++i)
    if (lambda[i * q + i] <= 0) return DATAMUNGE_DOMAIN_ERROR;
  for (i = 0; i < qq; ++i) identity[i] = 0.0;
  for (i = 0; i < q; ++i) identity[i * q + i] = 1.0;
  if (datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(csquare(lambda, q), 1, csquare(identity, q),
                                                              square(block, q)) != DATAMUNGE_OK)
    return DATAMUNGE_RUNTIME_ERROR;
  for (g = 0; g < c->num_groups; ++g) {
    const size_t offset = c->p + g * q;
    for (a = 0; a < q; ++a)
      for (j = 0; j < q; ++j) out[(offset + a) * n_latent + offset + j] = block[a * q + j];
  }
  return DATAMUNGE_OK;
}

/** @brief Residual SD exp(theta[lambda_count]) for the Gaussian likelihood. */
static datamunge_status sigma_evaluate(void* self, const double* theta, size_t theta_dim, double* value) {
  (void)theta_dim;
  *value = exp(theta[*(const size_t*)self]);
  return DATAMUNGE_OK;
}

/** @brief Proper uniform log density on the theta box. */
typedef struct Prior {
  const double* lower;   /**< Lower bounds. */
  const double* upper;   /**< Upper bounds. */
  double log_normalizer; /**< Sum of log box widths. */
} Prior;

static datamunge_status prior_evaluate(void* self, const double* theta, size_t theta_dim, double* value) {
  const Prior* c = (const Prior*)self;
  size_t d;
  for (d = 0; d < theta_dim; ++d) {
    if (theta[d] < c->lower[d] || theta[d] > c->upper[d]) {
      *value = -INFINITY;
      return DATAMUNGE_OK;
    }
  }
  *value = -c->log_normalizer;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_inla_mixed_model_fit(const datamunge_stats_INLAMixedModelOptions* o,
                                                      datamunge_cmat_f64 x, const double* y, datamunge_cmat_f64 z,
                                                      const size_t* group_index, size_t num_groups,
                                                      datamunge_mat_f64 latent_design,
                                                      datamunge_bayes_INLAResult* out) {
  const size_t n = x.rows, p = x.cols, q = z.cols;
  const size_t lambda_count = datamunge_stats_inla_mixed_model_lambda_count(q);
  const int has_sigma = o->family == DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN;
  const size_t theta_dim = lambda_count + (has_sigma ? 1 : 0);
  size_t n_latent, i, j, k, idx;
  double* bounds = NULL; /* lower, upper, init */
  double* work = NULL;
  double *lower, *upper, *init;
  datamunge_bayes_INLAOptions inla;
  datamunge_bayes_INLALikelihood likelihood;
  datamunge_bayes_INLAPrecision precision;
  datamunge_bayes_INLAScalar log_prior, sigma;
  datamunge_cmat_f64 design;
  Precision pc;
  Prior prior;
  datamunge_status st;

  if (z.rows != n || q == 0 || num_groups > (SIZE_MAX - p) / q || latent_design.rows != n ||
      latent_design.cols != p + q * num_groups)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "INLAMixedModel: inconsistent design dimensions");
  n_latent = p + q * num_groups;
  for (i = 0; i < n; ++i)
    if (group_index[i] >= num_groups)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "INLAMixedModel: group index out of range");

  /* D = [X | block-placed Z]: row i's random-effect entries land in its group's q-wide block. */
  for (i = 0; i < n; ++i) {
    double* row = latent_design.data + (ptrdiff_t)i * latent_design.row_stride;
    const size_t offset = p + group_index[i] * q;
    for (j = 0; j < n_latent; ++j) row[(ptrdiff_t)j * latent_design.col_stride] = 0.0;
    for (j = 0; j < p; ++j)
      row[(ptrdiff_t)j * latent_design.col_stride] = x.data[(ptrdiff_t)i * x.row_stride + (ptrdiff_t)j * x.col_stride];
    for (k = 0; k < q; ++k)
      row[(ptrdiff_t)(offset + k) * latent_design.col_stride] =
          z.data[(ptrdiff_t)i * z.row_stride + (ptrdiff_t)k * z.col_stride];
  }

  if (theta_dim <= SIZE_MAX / (3 * sizeof(double))) bounds = (double*)datamunge_alloc(3 * theta_dim * sizeof(double));
  if (q <= SIZE_MAX / 3 / q / sizeof(double)) work = (double*)datamunge_alloc(3 * q * q * sizeof(double));
  if (!bounds || !work) {
    datamunge_free(bounds);
    datamunge_free(work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "INLAMixedModel: out of memory");
  }
  lower = bounds;
  upper = bounds + theta_dim;
  init = bounds + 2 * theta_dim;
  idx = 0;
  for (i = 0; i < q; ++i) {
    for (j = 0; j <= i; ++j) {
      if (i == j) {
        double t;
        lower[idx] = o->lambda_diag_epsilon;
        upper[idx] = o->lambda_bound;
        t = 1.0 < lower[idx] ? lower[idx] : 1.0; /* std::clamp(1.0, lower, upper) */
        init[idx] = upper[idx] < t ? upper[idx] : t;
      } else {
        lower[idx] = -o->lambda_bound;
        upper[idx] = o->lambda_bound;
        init[idx] = 0.0;
      }
      ++idx;
    }
  }
  if (has_sigma) {
    double mean_y = 0.0, ss = 0.0, var, sd, response_log_sd;
    for (i = 0; i < n; ++i) mean_y += y[i];
    mean_y /= (double)n;
    for (i = 0; i < n; ++i) ss += (y[i] - mean_y) * (y[i] - mean_y);
    var = ss / (double)(n > 1 ? n - 1 : 1);
    sd = sqrt(1e-6 < var ? var : 1e-6);
    response_log_sd = log(sd);
    lower[lambda_count] = response_log_sd - o->log_sigma_search_radius;
    upper[lambda_count] = response_log_sd + o->log_sigma_search_radius;
    init[lambda_count] = response_log_sd;
  }

  pc.p = p;
  pc.q = q;
  pc.num_groups = num_groups;
  pc.lambda_count = lambda_count;
  pc.tau0 = 1.0 / (o->fixed_effect_prior_sd * o->fixed_effect_prior_sd);
  pc.work = work;
  precision.self = &pc;
  precision.evaluate = precision_evaluate;

  sigma.self = (void*)&lambda_count;
  sigma.evaluate = sigma_evaluate;
  switch (o->family) {
    case DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN:
      likelihood.self = &sigma;
      likelihood.evaluate = datamunge_bayes_inla_gaussian_likelihood_evaluate;
      break;
    case DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL:
      likelihood = datamunge_bayes_inla_binomial_logit_likelihood();
      break;
    default:
      likelihood = datamunge_bayes_inla_poisson_log_likelihood();
      break;
  }

  prior.lower = lower;
  prior.upper = upper;
  prior.log_normalizer = 0;
  for (i = 0; i < theta_dim; ++i) prior.log_normalizer += log(upper[i] - lower[i]);
  log_prior.self = &prior;
  log_prior.evaluate = prior_evaluate;

  inla = datamunge_bayes_INLAOptions_default();
  inla.strategy = o->strategy;
  inla.grid_points_per_dim = o->grid_points_per_dim;
  inla.grid_span = o->grid_span;
  inla.mode_population_size = o->mode_population_size;
  inla.mode_max_generations = o->mode_max_generations;
  inla.seed = o->seed;
  design.data = latent_design.data;
  design.rows = latent_design.rows;
  design.cols = latent_design.cols;
  design.row_stride = latent_design.row_stride;
  design.col_stride = latent_design.col_stride;
  st = datamunge_bayes_INLA_fit(&inla, design, y, n, &likelihood, &precision, &log_prior, lower, theta_dim, upper,
                                theta_dim, init, theta_dim, out);
  datamunge_free(bounds);
  datamunge_free(work);
  return st;
}

datamunge_status datamunge_stats_inla_mixed_model_std_devs(const double* theta, size_t theta_size, size_t q,
                                                          double* sd) {
  const size_t lambda_count = datamunge_stats_inla_mixed_model_lambda_count(q);
  double* lambda = NULL;
  datamunge_status st;
  size_t i, k;
  if (theta_size < lambda_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "build_lambda: theta has fewer than q(q+1)/2 entries");
  if (q == 0) return DATAMUNGE_OK;
  if (q <= SIZE_MAX / q / sizeof(double)) lambda = (double*)datamunge_alloc(q * q * sizeof(double));
  if (!lambda) return datamunge_error(DATAMUNGE_NO_MEMORY, "INLAMixedModel: out of memory");
  st = datamunge_stats_detail_build_lambda(theta, lambda_count, q, square(lambda, q));
  if (st == DATAMUNGE_OK) {
    for (i = 0; i < q; ++i) {
      double s = 0.0;
      for (k = 0; k < q; ++k) s += lambda[i * q + k] * lambda[i * q + k];
      sd[i] = sqrt(s);
    }
  }
  datamunge_free(lambda);
  return st;
}

datamunge_status datamunge_stats_inla_mixed_model_residual_std_dev(int family, const double* theta, size_t theta_size,
                                                                  size_t q, double* sd) {
  const size_t lambda_count = datamunge_stats_inla_mixed_model_lambda_count(q);
  if (family != DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "INLAMixedModel::residual_std_dev: only defined for the Gaussian family");
  if (theta_size <= lambda_count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "INLAMixedModel: theta has no residual log SD");
  *sd = exp(theta[lambda_count]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_inla_mixed_model_variance_components(const double* theta_grid, const double* weights,
                                                                     size_t k, size_t theta_dim, size_t q,
                                                                     int has_residual, double* mean, double* sd) {
  const size_t lambda_count = datamunge_stats_inla_mixed_model_lambda_count(q);
  const size_t dims = q + (has_residual ? 1 : 0);
  double* values = NULL;
  double* lambda = NULL;
  datamunge_status st = DATAMUNGE_OK;
  size_t i, j, l;
  if (theta_dim < lambda_count + (has_residual ? 1 : 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLAMixedModel: theta grid too narrow");
  for (j = 0; j < dims; ++j) mean[j] = sd[j] = 0;
  if (dims == 0) return DATAMUNGE_OK;
  if (k <= SIZE_MAX / dims / sizeof(double)) values = (double*)datamunge_alloc(k * dims * sizeof(double) + 1);
  if (q <= SIZE_MAX / (q + 1) / sizeof(double)) lambda = (double*)datamunge_alloc(q * q * sizeof(double) + 1);
  if (!values || !lambda) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "INLAMixedModel: out of memory");
    goto done;
  }
  for (i = 0; i < k; ++i) {
    const double* theta = theta_grid + i * theta_dim;
    st = datamunge_stats_detail_build_lambda(theta, lambda_count, q, square(lambda, q));
    if (st != DATAMUNGE_OK) goto done;
    for (j = 0; j < q; ++j) {
      double v = 0;
      for (l = 0; l <= j; ++l) v += lambda[j * q + l] * lambda[j * q + l];
      values[i * dims + j] = sqrt(v);
    }
    if (dims > q) values[i * dims + q] = exp(theta[lambda_count]);
  }
  for (j = 0; j < dims; ++j) {
    for (i = 0; i < k; ++i) mean[j] += weights[i] * values[i * dims + j];
    for (i = 0; i < k; ++i) sd[j] += weights[i] * (values[i * dims + j] - mean[j]) * (values[i * dims + j] - mean[j]);
    sd[j] = sqrt(sd[j]);
  }
done:
  datamunge_free(values);
  datamunge_free(lambda);
  return st;
}

double datamunge_stats_inla_mixed_model_inverse_link(int family, double eta) {
  switch (family) {
    case DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN:
      return eta;
    case DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL:
      return 1.0 / (1.0 + exp(-eta));
    case DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON:
      return exp(eta);
    default:
      return 0.0;
  }
}
