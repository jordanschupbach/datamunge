/* Tests for bayes/inla_diagnostics.h. */
#include <datamunge/bayes/inla_diagnostics.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stddef.h>

/* Unit-variance Gaussian observation density. */
static datamunge_status gauss(void* self, double y, double eta, const double* theta, size_t theta_dim,
                              datamunge_bayes_INLALikelihoodPoint* out) {
  (void)self;
  (void)theta;
  (void)theta_dim;
  out->log_density = -0.5 * (y - eta) * (y - eta) - 0.5 * log(2 * 3.14159265358979323846);
  out->score = y - eta;
  out->curvature = 1;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* self, double y, double eta, const double* theta, size_t theta_dim,
                                datamunge_bayes_INLALikelihoodPoint* out) {
  (void)self;
  (void)y;
  (void)eta;
  (void)theta;
  (void)theta_dim;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
}

int main(void) {
  /* Two retained points, p = 2, theta_dim = 1. */
  const double theta_grid[] = {-1, 1};
  const double weights[] = {0.25, 0.75};
  const double volumes[] = {0.5, 0.5};
  const double logpost[] = {-2, -1};
  const size_t iterations[] = {3, 4};
  const double gradient[] = {1e-9, 2e-9};
  const double means0[] = {0, 5}, means1[] = {0, 6};
  const double cov0[] = {1, 0.1, 0.1, 4}, cov1[] = {1, 0, 0, 9};
  const double latent_mean[] = {0, 5.75}, latent_sd[] = {1, 3}, within[] = {1, 7.75}, between[] = {0, 0.1875};
  datamunge_cvec_f64 means[2];
  datamunge_cmat_f64 covs[2];
  datamunge_bayes_INLAResultView v;
  double total[2], density[3], q = 0, *table = NULL;
  size_t rows = 0, cols = 0;

  means[0] = datamunge_cvec_f64_of(means0, 2);
  means[1] = datamunge_cvec_f64_of(means1, 2);
  covs[0] = datamunge_cmat_f64_of(cov0, 2, 2);
  covs[1] = datamunge_cmat_f64_of(cov1, 2, 2);
  v.latent_mean = datamunge_cvec_f64_of(latent_mean, 2);
  v.latent_sd = datamunge_cvec_f64_of(latent_sd, 2);
  v.latent_within_variance = datamunge_cvec_f64_of(within, 2);
  v.latent_between_variance = datamunge_cvec_f64_of(between, 2);
  v.theta_dim = 1;
  v.theta_grid = datamunge_cvec_f64_of(theta_grid, 2);
  v.theta_grid_weights = datamunge_cvec_f64_of(weights, 2);
  v.theta_grid_cell_volumes = datamunge_cvec_f64_of(volumes, 2);
  v.theta_log_posterior = datamunge_cvec_f64_of(logpost, 2);
  v.conditional_iterations = iterations;
  v.conditional_iterations_size = 2;
  v.conditional_gradient_inf = datamunge_cvec_f64_of(gradient, 2);
  v.conditional_means = means;
  v.conditional_means_size = 2;
  v.conditional_covariances = covs;
  v.conditional_covariances_size = 2;

  /* Summary: total variance = sd^2. */
  CHECK_OK(datamunge_bayes_inla_latent_summary(&v, total));
  CHECK(total[0] == 1 && total[1] == 9);

  /* Grid table: 2 x (1 + 5 + 2), column-major. */
  CHECK_OK(datamunge_bayes_inla_grid_table(&v, &table, &rows, &cols));
  CHECK(rows == 2 && cols == 8);
  CHECK(table[0] == -1 && table[1] == 1);         /* theta_0 */
  CHECK(table[2] == 0.25 && table[3] == 0.75);    /* weight */
  CHECK(table[8] == 3 && table[9] == 4);          /* iterations */
  CHECK(table[14] == 5 && table[15] == 6);        /* mode_1 */
  datamunge_free(table);

  /* Component 0 is N(0, 1) under both points. */
  {
    const double x[] = {0, 1, -2};
    CHECK_OK(datamunge_bayes_inla_latent_density(&v, 0, x, 3, density));
    CHECK_NEAR(density[0], 0.3989422804014327, 1e-15);
    CHECK_NEAR(density[1], 0.24197072451914337, 1e-15);
    CHECK_NEAR(density[2], 0.05399096651318806, 1e-15);
  }
  CHECK_OK(datamunge_bayes_inla_latent_quantile(&v, 0, 0.5, &q));
  CHECK_NEAR(q, 0, 1e-12);
  CHECK_OK(datamunge_bayes_inla_latent_quantile(&v, 0, 0.975, &q));
  CHECK_NEAR(q, 1.959963984540054, 1e-9);

  /* Conditional table. */
  {
    const datamunge_bayes_INLAConditionalView c = {datamunge_cvec_f64_of(means0, 2), datamunge_cmat_f64_of(cov0, 2, 2)};
    double sd[2];
    CHECK_OK(datamunge_bayes_inla_conditional_table(&c, sd));
    CHECK(sd[0] == 1 && sd[1] == 2);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_bayes_inla_latent_density(&v, 2, NULL, 0, density), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA diagnostics: invalid component");
  CHECK_STATUS(datamunge_bayes_inla_latent_quantile(&v, 0, 1, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLA quantile: invalid coordinate or probability");
  {
    const double x = NAN;
    CHECK_STATUS(datamunge_bayes_inla_latent_density(&v, 0, &x, 1, density), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA diagnostics: nonfinite evaluation point");
  }
  {
    datamunge_bayes_INLAResultView bad = v;
    const double unnormalized[] = {0.5, 0.75};
    bad.theta_grid_weights = datamunge_cvec_f64_of(unnormalized, 2);
    CHECK_STATUS(datamunge_bayes_inla_latent_quantile(&bad, 0, 0.5, &q), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA diagnostics: weights not normalized");
    bad = v;
    bad.conditional_means_size = 1;
    CHECK_STATUS(datamunge_bayes_inla_grid_table(&bad, &table, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA diagnostics: incompatible mixture shapes");
    CHECK(table == NULL);
    bad = v;
    bad.conditional_iterations_size = 1;
    CHECK_STATUS(datamunge_bayes_inla_grid_table(&bad, &table, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA diagnostics: grid diagnostic shape mismatch");
    bad = v;
    bad.latent_sd = datamunge_cvec_f64_of(latent_sd, 1);
    CHECK_STATUS(datamunge_bayes_inla_latent_summary(&bad, total), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA diagnostics: moment shape mismatch");
  }

  /* Scalar reference: y = {1, 2, 3}, N(0, 1) prior, unit noise -> posterior N(1.5, 1/4). */
  {
    const double y[] = {1, 2, 3};
    const datamunge_bayes_INLALikelihood L = {NULL, gauss};
    const datamunge_bayes_INLALikelihood bad = {NULL, failing};
    const datamunge_bayes_INLALikelihood none = {NULL, NULL};
    datamunge_bayes_GridPosterior r;
    CHECK_OK(datamunge_bayes_inla_scalar_reference(y, 3, &L, 1, NULL, 0, -6, 8, 2001, &r));
    CHECK(r.dim == 1 && r.points == 2001);
    CHECK_NEAR(r.mean[0], 1.5, 1e-6);
    CHECK_NEAR(r.sd[0], 0.5, 1e-5);
    datamunge_bayes_GridPosterior_free(&r);
    CHECK_STATUS(datamunge_bayes_inla_scalar_reference(y, 3, &bad, 1, NULL, 0, -6, 8, 21, &r), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "boom");
    CHECK_STATUS(datamunge_bayes_inla_scalar_reference(y, 3, &none, 1, NULL, 0, -6, 8, 21, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA reference: nonempty model and positive precision required");
    CHECK_STATUS(datamunge_bayes_inla_scalar_reference(y, 3, &L, 0, NULL, 0, -6, 8, 21, &r), DATAMUNGE_INVALID_ARGUMENT);
    {
      const double t = INFINITY;
      CHECK_STATUS(datamunge_bayes_inla_scalar_reference(y, 3, &L, 1, &t, 1, -6, 8, 21, &r), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "INLA reference: nonfinite theta");
    }
  }
  return check_finish();
}
