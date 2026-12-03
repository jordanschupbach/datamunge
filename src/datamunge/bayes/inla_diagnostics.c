/** @file inla_diagnostics.c
 *  @brief INLA diagnostic tables, retained marginal mixtures and the direct scalar reference
 *         (see inla_diagnostics.h). */
#include <datamunge/bayes/inla_diagnostics.h>

#include <datamunge/base/alloc.h>
#include <datamunge/bayes/distributions.h>
#include <datamunge/optim/function_types.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

/** @brief Element i of a strided vector. */
static double at(const datamunge_cvec_f64* v, size_t i) { return v->data[(ptrdiff_t)i * v->stride]; }

/** @brief Element (i, j) of a strided matrix. */
static double at2(const datamunge_cmat_f64* m, size_t i, size_t j) {
  return m->data[(ptrdiff_t)i * m->row_stride + (ptrdiff_t)j * m->col_stride];
}

datamunge_bayes_INLAResultView datamunge_bayes_INLAResult_view(const datamunge_bayes_INLAResult* r,
                                                             datamunge_cvec_f64* means,
                                                             datamunge_cmat_f64* covariances) {
  datamunge_bayes_INLAResultView v;
  const size_t k = r->grid_size, p = r->latent_dim;
  size_t i;
  for (i = 0; i < k; ++i) {
    means[i] = datamunge_cvec_f64_of(r->conditional_means + i * p, p);
    covariances[i] = datamunge_cmat_f64_of(r->conditional_covariances + i * p * p, p, p);
  }
  v.latent_mean = datamunge_cvec_f64_of(r->latent_mean, p);
  v.latent_sd = datamunge_cvec_f64_of(r->latent_sd, p);
  v.latent_within_variance = datamunge_cvec_f64_of(r->latent_within_variance, p);
  v.latent_between_variance = datamunge_cvec_f64_of(r->latent_between_variance, p);
  v.theta_dim = r->theta_dim;
  v.theta_grid = datamunge_cvec_f64_of(r->theta_grid, k * r->theta_dim);
  v.theta_grid_weights = datamunge_cvec_f64_of(r->theta_grid_weights, k);
  v.theta_grid_cell_volumes = datamunge_cvec_f64_of(r->theta_grid_cell_volumes, k);
  v.theta_log_posterior = datamunge_cvec_f64_of(r->theta_log_posterior, k);
  v.conditional_iterations = r->conditional_iterations;
  v.conditional_iterations_size = k;
  v.conditional_gradient_inf = datamunge_cvec_f64_of(r->conditional_gradient_inf, k);
  v.conditional_means = means;
  v.conditional_means_size = k;
  v.conditional_covariances = covariances;
  v.conditional_covariances_size = k;
  return v;
}

/** @brief Checks shapes, normalization and Gaussian components of a retained mixture. */
static datamunge_status validate_mixture(const datamunge_bayes_INLAResultView* fit) {
  const size_t k = fit->theta_grid_weights.size, p = fit->latent_mean.size;
  double total = 0;
  size_t i, j;
  if (!k || !p || fit->theta_dim == 0 || fit->theta_grid.size != k * fit->theta_dim ||
      fit->conditional_means_size != k || fit->conditional_covariances_size != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: incompatible mixture shapes");
  for (i = 0; i < k; ++i) {
    const double w = at(&fit->theta_grid_weights, i);
    const datamunge_cvec_f64* mean = &fit->conditional_means[i];
    const datamunge_cmat_f64* cov = &fit->conditional_covariances[i];
    if (!isfinite(w) || w < 0 || mean->size != p || cov->rows != p || cov->cols != p)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid mixture component");
    total += w;
    for (j = 0; j < p; ++j)
      if (!isfinite(at(mean, j)) || !isfinite(at2(cov, j, j)) || at2(cov, j, j) <= 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid Gaussian moments");
  }
  if (!isfinite(total) || fabs(total - 1) > 1e-9)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: weights not normalized");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_conditional_table(const datamunge_bayes_INLAConditionalView* fit, double* sd) {
  const size_t p = fit->mode.size;
  size_t j;
  if (!p || fit->covariance.rows != p || fit->covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid conditional shape");
  for (j = 0; j < p; ++j) {
    const double v = at2(&fit->covariance, j, j);
    if (!isfinite(at(&fit->mode, j)) || !isfinite(v) || v <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid conditional variance/mode");
    sd[j] = sqrt(v);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_latent_summary(const datamunge_bayes_INLAResultView* fit,
                                                     double* total_variance) {
  const size_t p = fit->latent_mean.size;
  size_t j;
  if (fit->latent_sd.size != p || fit->latent_within_variance.size != p || fit->latent_between_variance.size != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: moment shape mismatch");
  for (j = 0; j < p; ++j) {
    const double m = at(&fit->latent_mean, j), s = at(&fit->latent_sd, j);
    const double w = at(&fit->latent_within_variance, j), b = at(&fit->latent_between_variance, j);
    if (!isfinite(m) || !isfinite(s) || s < 0 || !isfinite(w) || w < 0 || !isfinite(b) || b < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid mixture moments");
    total_variance[j] = s * s;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_grid_table(const datamunge_bayes_INLAResultView* fit, double** table,
                                                 size_t* rows, size_t* cols) {
  size_t k, p, d, width, i, j;
  double* out;
  *table = NULL;
  *rows = 0;
  *cols = 0;
  DATAMUNGE_TRY(validate_mixture(fit));
  k = fit->theta_grid_weights.size;
  p = fit->latent_mean.size;
  d = fit->theta_dim;
  if (fit->theta_grid_cell_volumes.size != k || fit->theta_log_posterior.size != k ||
      fit->conditional_iterations_size != k || fit->conditional_gradient_inf.size != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: grid diagnostic shape mismatch");
  if (d > SIZE_MAX - 5 - p) return datamunge_error(DATAMUNGE_NO_MEMORY, "INLA diagnostics: table too large");
  width = d + 5 + p;
  if (width > SIZE_MAX / sizeof(double) / k) return datamunge_error(DATAMUNGE_NO_MEMORY, "INLA diagnostics: table too large");
  out = (double*)datamunge_alloc(k * width * sizeof(double));
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "INLA diagnostics: out of memory");
  for (j = 0; j < d; ++j)
    for (i = 0; i < k; ++i) out[j * k + i] = at(&fit->theta_grid, i * d + j);
  for (i = 0; i < k; ++i) {
    out[(d + 0) * k + i] = at(&fit->theta_grid_weights, i);
    out[(d + 1) * k + i] = at(&fit->theta_grid_cell_volumes, i);
    out[(d + 2) * k + i] = at(&fit->theta_log_posterior, i);
    out[(d + 3) * k + i] = (double)fit->conditional_iterations[i];
    out[(d + 4) * k + i] = at(&fit->conditional_gradient_inf, i);
  }
  for (j = 0; j < p; ++j)
    for (i = 0; i < k; ++i) out[(d + 5 + j) * k + i] = at(&fit->conditional_means[i], j);
  *table = out;
  *rows = k;
  *cols = width;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_latent_density(const datamunge_bayes_INLAResultView* fit, size_t component,
                                                     const double* values, size_t count, double* density) {
  size_t i, k;
  DATAMUNGE_TRY(validate_mixture(fit));
  if (component >= fit->latent_mean.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: invalid component");
  for (i = 0; i < count; ++i) {
    const double v = values[i];
    double d = 0;
    if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA diagnostics: nonfinite evaluation point");
    for (k = 0; k < fit->theta_grid_weights.size; ++k)
      d += at(&fit->theta_grid_weights, k) *
           exp(datamunge_bayes_normal_lpdf(v, at(&fit->conditional_means[k], component),
                                           sqrt(at2(&fit->conditional_covariances[k], component, component))));
    density[i] = d;
  }
  return DATAMUNGE_OK;
}

/** @brief Mixture CDF at @p x; erfc keeps stable Gaussian tail probabilities. */
static double mixture_cdf(const datamunge_bayes_INLAResultView* fit, size_t component, double x) {
  double p = 0;
  size_t i;
  for (i = 0; i < fit->theta_grid_weights.size; ++i)
    p += at(&fit->theta_grid_weights, i) * .5 *
         erfc((at(&fit->conditional_means[i], component) - x) /
              sqrt(2 * at2(&fit->conditional_covariances[i], component, component)));
  return p;
}

datamunge_status datamunge_bayes_inla_latent_quantile(const datamunge_bayes_INLAResultView* fit, size_t component,
                                                      double probability, double* out) {
  double lower = INFINITY, upper = -INFINITY;
  size_t i;
  int iteration;
  DATAMUNGE_TRY(validate_mixture(fit));
  if (component >= fit->latent_mean.size || !isfinite(probability) || probability <= 0 || probability >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA quantile: invalid coordinate or probability");
  for (i = 0; i < fit->theta_grid_weights.size; ++i) {
    const double m = at(&fit->conditional_means[i], component),
                 sd = sqrt(at2(&fit->conditional_covariances[i], component, component));
    const double lo = m - 10 * sd, hi = m + 10 * sd;
    lower = lo < lower ? lo : lower;
    upper = upper < hi ? hi : upper;
  }
  while (mixture_cdf(fit, component, lower) > probability) lower -= upper - lower;
  while (mixture_cdf(fit, component, upper) < probability) upper += upper - lower;
  for (iteration = 0; iteration < 120; ++iteration) {
    const double middle = lower / 2 + upper / 2;
    if (middle == lower || middle == upper) break;
    if (mixture_cdf(fit, component, middle) < probability)
      lower = middle;
    else
      upper = middle;
  }
  *out = lower / 2 + upper / 2;
  return DATAMUNGE_OK;
}

/** @brief The borrowed scalar-intercept model. */
typedef struct ScalarDensity {
  const double* y;                                /**< Observations. */
  size_t n;                                       /**< Their count. */
  const datamunge_bayes_INLALikelihood* likelihood; /**< Observation callback. */
  double q;                                       /**< Prior precision. */
  const double* theta;                            /**< Fixed hyperparameters. */
  size_t theta_dim;                               /**< Their count. */
} ScalarDensity;

/** @brief Log likelihood plus normal log prior at x[0], without Laplace approximation. */
static datamunge_status scalar_density(void* self, const double* x, size_t n, double* value) {
  const ScalarDensity* m = (const ScalarDensity*)self;
  double lp = datamunge_bayes_normal_lpdf(x[0], 0, 1 / sqrt(m->q));
  size_t i;
  (void)n;
  for (i = 0; i < m->n; ++i) {
    datamunge_bayes_INLALikelihoodPoint pt = {0, 0, 0};
    DATAMUNGE_TRY(m->likelihood->evaluate(m->likelihood->self, m->y[i], x[0], m->theta, m->theta_dim, &pt));
    lp += pt.log_density;
  }
  *value = lp;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_inla_scalar_reference(const double* y, size_t n,
                                                       const datamunge_bayes_INLALikelihood* likelihood,
                                                       double precision, const double* theta, size_t theta_dim,
                                                       double lower, double upper, size_t points,
                                                       datamunge_bayes_GridPosterior* out) {
  ScalarDensity model;
  datamunge_optim_ArbitraryFunction fn;
  size_t i;
  if (!n || !likelihood || !likelihood->evaluate || !isfinite(precision) || precision <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA reference: nonempty model and positive precision required");
  for (i = 0; i < n; ++i)
    if (!isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA reference: nonfinite response");
  for (i = 0; i < theta_dim; ++i)
    if (!isfinite(theta[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "INLA reference: nonfinite theta");
  model.y = y;
  model.n = n;
  model.likelihood = likelihood;
  model.q = precision;
  model.theta = theta;
  model.theta_dim = theta_dim;
  fn.self = &model;
  fn.evaluate = scalar_density;
  return datamunge_bayes_grid_posterior(&fn, &lower, 1, &upper, 1, points, out);
}
