/** @file inla_test.c
 *  @brief The C INLA: likelihood families, conjugate conditional fits, EB and grid fits,
 *         and error reporting. */
#include <datamunge/bayes/distributions.h>
#include <datamunge/bayes/inla.h>

#include <math.h>

#include "../check.h"

static datamunge_status constant_sigma(void* self, const double* theta, size_t n, double* value) {
  (void)theta;
  (void)n;
  *value = *(const double*)self;
  return DATAMUNGE_OK;
}

static datamunge_status log_precision(void* self, const double* theta, size_t n, double* q, size_t p) {
  (void)self;
  (void)n;
  if (p != 1) return DATAMUNGE_INVALID_ARGUMENT;
  q[0] = exp(theta[0]);
  return DATAMUNGE_OK;
}

static datamunge_status failing_precision(void* self, const double* theta, size_t n, double* q, size_t p) {
  (void)self;
  (void)theta;
  (void)n;
  (void)q;
  (void)p;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "precision failed");
}

static datamunge_status std_normal_prior(void* self, const double* theta, size_t n, double* value) {
  (void)self;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += datamunge_bayes_normal_lpdf(theta[i], 0, 1);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status failing_likelihood(void* self, double y, double eta, const double* theta, size_t n,
                                           datamunge_bayes_INLALikelihoodPoint* out) {
  (void)self;
  (void)y;
  (void)eta;
  (void)theta;
  (void)n;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "likelihood failed");
}

int main(void) {
  const double pi = 3.14159265358979323846;

  /* Options. */
  datamunge_bayes_INLAOptions o = datamunge_bayes_INLAOptions_default();
  CHECK(o.strategy == DATAMUNGE_BAYES_INLA_GRID);
  CHECK(o.newton_max_iterations == 100 && o.grid_points_per_dim == 7 && o.mode_population_size == 40);
  CHECK(o.mode_max_generations == 200 && o.seed == 42 && o.newton_tolerance == 1e-8 && o.grid_span == 4);
  CHECK_OK(datamunge_bayes_INLAOptions_validate(&o));
  datamunge_bayes_INLAOptions bad = o;
  bad.strategy = 7;
  CHECK_STATUS(datamunge_bayes_INLAOptions_validate(&bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA: invalid strategy");
  bad = o;
  bad.mode_population_size = 3;
  CHECK_STATUS(datamunge_bayes_INLAOptions_validate(&bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA: invalid numerical controls");
  bad = o;
  bad.grid_points_per_dim = 4;
  CHECK_STATUS(datamunge_bayes_INLAOptions_validate(&bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA: grid points must be odd and at least three");
  bad.strategy = DATAMUNGE_BAYES_INLA_EMPIRICAL_BAYES; /* grid size irrelevant for EB */
  CHECK_OK(datamunge_bayes_INLAOptions_validate(&bad));

  /* Likelihood families. */
  datamunge_bayes_INLALikelihoodPoint pt;
  CHECK_OK(datamunge_bayes_inla_binomial_logit_likelihood_evaluate(NULL, 1, 0, NULL, 0, &pt));
  CHECK(pt.score == 0.5 && pt.curvature == 0.25);
  CHECK_NEAR(pt.log_density, -log(2.0), 1e-15);
  CHECK_STATUS(datamunge_bayes_inla_binomial_logit_likelihood_evaluate(NULL, 0.5, 0, NULL, 0, &pt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA Bernoulli: y must be zero or one and eta finite");
  CHECK_OK(datamunge_bayes_inla_binomial_logit_likelihood_evaluate(NULL, 0, -800, NULL, 0, &pt));
  CHECK(pt.log_density == 0 && pt.score == 0 && pt.curvature == 0); /* stable tails */
  CHECK_OK(datamunge_bayes_inla_poisson_log_likelihood_evaluate(NULL, 2, 0, NULL, 0, &pt));
  CHECK(pt.score == 1 && pt.curvature == 1);
  CHECK_NEAR(pt.log_density, -1 - log(2.0), 1e-15);
  CHECK_STATUS(datamunge_bayes_inla_poisson_log_likelihood_evaluate(NULL, 1.5, 0, NULL, 0, &pt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA Poisson: finite nonnegative integer count and finite eta required");
  datamunge_bayes_INLALikelihood table = datamunge_bayes_inla_poisson_log_likelihood();
  CHECK(table.evaluate == &datamunge_bayes_inla_poisson_log_likelihood_evaluate);
  table = datamunge_bayes_inla_binomial_logit_likelihood();
  CHECK(table.evaluate == &datamunge_bayes_inla_binomial_logit_likelihood_evaluate && table.self == NULL);

  double                           sigma_two = 2.0;
  const datamunge_bayes_INLAScalar sigma2    = {&sigma_two, &constant_sigma};
  CHECK_OK(datamunge_bayes_inla_gaussian_likelihood(&sigma2, &table));
  CHECK_OK(table.evaluate(table.self, 3, 1, NULL, 0, &pt));
  CHECK(pt.score == 0.5 && pt.curvature == 0.25);
  CHECK(pt.log_density == datamunge_bayes_normal_lpdf(3, 1, 2));
  CHECK_STATUS(table.evaluate(table.self, INFINITY, 1, NULL, 0, &pt), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA Gaussian: finite y/eta required");
  double                           sigma_zero = 0.0;
  const datamunge_bayes_INLAScalar sigma0     = {&sigma_zero, &constant_sigma};
  CHECK_STATUS(datamunge_bayes_inla_gaussian_likelihood_evaluate((void*)&sigma0, 1, 1, NULL, 0, &pt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA Gaussian: finite positive representable variance required");
  CHECK_STATUS(datamunge_bayes_inla_gaussian_likelihood(NULL, &table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "inla_gaussian_likelihood: sigma callback required");

  /* Conjugate conditional: x ~ N(0, 1), y_i ~ N(x, 1), y = (1, 2, 3). */
  double                           sigma_one = 1.0;
  const datamunge_bayes_INLAScalar sigma1    = {&sigma_one, &constant_sigma};
  datamunge_bayes_INLALikelihood   gauss;
  CHECK_OK(datamunge_bayes_inla_gaussian_likelihood(&sigma1, &gauss));
  const double ones[3] = {1, 1, 1}, y[3] = {1, 2, 3}, one = 1;
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(ones, 3, 1);
  datamunge_bayes_INLAConditional c;
  CHECK_OK(datamunge_bayes_INLA_conditional(&o, design, y, 3, &gauss, datamunge_cmat_f64_of(&one, 1, 1), NULL, 0, &c));
  CHECK(c.latent_dim == 1);
  CHECK_NEAR(c.mode[0], 1.5, 1e-12);
  CHECK_NEAR(c.covariance[0], 0.25, 1e-15);
  /* Marginal y ~ N(0, I + 11'): det 4, quadratic form 14 - 36/4 = 5. */
  CHECK_NEAR(c.log_marginal_likelihood, -1.5 * log(2 * pi) - 0.5 * log(4.0) - 2.5, 1e-12);
  CHECK(c.iterations >= 1 && c.gradient_inf < 1e-10);
  datamunge_bayes_INLAConditional_free(&c);
  CHECK(c.mode == NULL && c.covariance == NULL);
  datamunge_bayes_INLAConditional_free(NULL);

  CHECK_STATUS(datamunge_bayes_INLA_conditional(&o, design, y, 2, &gauss, datamunge_cmat_f64_of(&one, 1, 1), NULL, 0, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::conditional: nonempty aligned design and likelihood required");
  const double nan_theta = NAN;
  CHECK_STATUS(datamunge_bayes_INLA_conditional(&o, design, y, 3, &gauss, datamunge_cmat_f64_of(&one, 1, 1), &nan_theta, 1, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::conditional: nonfinite theta");
  const double two_by_two[4] = {1, 0, 0, 1};
  CHECK_STATUS(datamunge_bayes_INLA_conditional(&o, design, y, 3, &gauss, datamunge_cmat_f64_of(two_by_two, 2, 2), NULL, 0, &c),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "INLA::conditional: invalid precision or failed Newton convergence");
  const double negative = -1;
  CHECK_STATUS(datamunge_bayes_INLA_conditional(&o, design, y, 3, &gauss, datamunge_cmat_f64_of(&negative, 1, 1), NULL, 0, &c),
               DATAMUNGE_RUNTIME_ERROR);
  const datamunge_bayes_INLALikelihood fail_lik = {NULL, &failing_likelihood};
  CHECK_STATUS(datamunge_bayes_INLA_conditional(&o, design, y, 3, &fail_lik, datamunge_cmat_f64_of(&one, 1, 1), NULL, 0, &c),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "likelihood failed");

  /* Empirical Bayes fit: one conditional, NaN evidence. */
  const datamunge_bayes_INLAPrecision prec  = {NULL, &log_precision};
  const datamunge_bayes_INLAScalar    prior = {NULL, &std_normal_prior};
  const double lo = -5, hi = 5, init = 0;
  datamunge_bayes_INLAOptions eb = o;
  eb.strategy = DATAMUNGE_BAYES_INLA_EMPIRICAL_BAYES;
  datamunge_bayes_INLAResult r;
  CHECK_OK(datamunge_bayes_INLA_fit(&eb, design, y, 3, &gauss, &prec, &prior, &lo, 1, &hi, 1, &init, 1, &r));
  CHECK(r.grid_size == 1 && r.theta_dim == 1 && r.latent_dim == 1);
  CHECK(isnan(r.log_marginal_likelihood));
  CHECK(r.theta_grid_weights[0] == 1 && r.theta_sd[0] == 0 && r.grid_requested_points == 1);
  CHECK(r.theta_grid[0] == r.theta_mode[0] && r.theta_mean[0] == r.theta_mode[0]);
  CHECK(r.theta_log_posterior[0] == r.log_posterior_at_mode);
  CHECK(r.latent_between_variance[0] == 0 && r.grid_cell_volume == 1 && r.theta_grid_cell_volumes[0] == 1);
  CHECK(r.theta_mode[0] >= lo && r.theta_mode[0] <= hi);
  /* At theta, the conditional is conjugate: mode 6/(3 + e^theta), variance 1/(3 + e^theta). */
  const double tau = exp(r.theta_mode[0]);
  CHECK_NEAR(r.latent_mean[0], 6 / (3 + tau), 1e-9);
  CHECK_NEAR(r.conditional_covariances[0], 1 / (3 + tau), 1e-12);
  CHECK_NEAR(r.latent_sd[0] * r.latent_sd[0], r.latent_within_variance[0], 1e-15);
  datamunge_bayes_INLAResult_free(&r);
  CHECK(r.latent_mean == NULL && r.conditional_covariances == NULL);
  datamunge_bayes_INLAResult_free(NULL);

  /* Grid fit: normalized weights, variance decomposition, requested points. */
  datamunge_bayes_INLAOptions g = o;
  g.mode_population_size = 10;
  g.mode_max_generations = 30;
  CHECK_OK(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, &prec, &prior, &lo, 1, &hi, 1, &init, 1, &r));
  CHECK(r.grid_requested_points == 7 && r.grid_size + r.grid_skipped_points == 7);
  double wsum = 0, vsum = 0;
  for (size_t k = 0; k < r.grid_size; ++k) {
    wsum += r.theta_grid_weights[k];
    vsum += r.theta_grid_cell_volumes[k];
    CHECK(r.theta_grid_weights[k] >= 0);
    CHECK(r.theta_grid[k] >= lo && r.theta_grid[k] <= hi);
  }
  CHECK_NEAR(wsum, 1, 1e-14);
  CHECK(vsum > 0 && isfinite(r.log_marginal_likelihood));
  CHECK_NEAR(r.latent_sd[0] * r.latent_sd[0], r.latent_within_variance[0] + r.latent_between_variance[0], 1e-14);
  CHECK_NEAR(r.latent_covariance[0], r.latent_sd[0] * r.latent_sd[0], 1e-14);
  CHECK(r.theta_sd[0] > 0 && !r.grid_covariance_fallback);
  datamunge_bayes_INLAResult_free(&r);

  /* Fit errors. */
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, NULL, &prior, &lo, 1, &hi, 1, &init, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::fit: nonempty model and callbacks required");
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 2, &gauss, &prec, &prior, &lo, 1, &hi, 1, &init, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::fit: design row count must match y size");
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, &prec, &prior, &lo, 1, &hi, 1, &init, 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::fit: theta_init must be non-empty");
  const double lo5[5] = {-1, -1, -1, -1, -1}, hi5[5] = {1, 1, 1, 1, 1}, in5[5] = {0, 0, 0, 0, 0};
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, &prec, &prior, lo5, 5, hi5, 5, in5, 5, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "INLA::fit: theta_dim (5) exceeds the practical grid-integration limit (4); use "
            "INLAIntegrationStrategy::EmpiricalBayes for higher-dimensional theta");
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, &prec, &prior, &hi, 1, &lo, 1, &init, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA::fit: invalid hyperparameter box/initial value");
  const datamunge_bayes_INLAPrecision fail_prec = {NULL, &failing_precision};
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &gauss, &fail_prec, &prior, &lo, 1, &hi, 1, &init, 1, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "INLA::fit: failed to evaluate the Laplace approximation at the mode of theta");
  CHECK_STATUS(datamunge_bayes_INLA_fit(&g, design, y, 3, &fail_lik, &prec, &prior, &lo, 1, &hi, 1, &init, 1, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "likelihood failed");

  return check_finish();
}
