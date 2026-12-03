/* Tests for stats/inla_mixed_model.h. */
#include <datamunge/stats/inla_mixed_model.h>

#include "../check.h"

#include <math.h>
#include <stddef.h>

static datamunge_cmat_f64 cmat(const double* data, size_t rows, size_t cols) {
  datamunge_cmat_f64 m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static datamunge_mat_f64 mat(double* data, size_t rows, size_t cols) {
  datamunge_mat_f64 m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

int main(void) {
  datamunge_stats_INLAMixedModelOptions o = datamunge_stats_INLAMixedModelOptions_default();
  CHECK(o.family == DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN && o.strategy == DATAMUNGE_BAYES_INLA_GRID);
  CHECK(o.fixed_effect_prior_sd == 1000 && o.lambda_diag_epsilon == 1e-3 && o.lambda_bound == 5);
  CHECK(o.log_sigma_search_radius == 3 && o.grid_points_per_dim == 7 && o.grid_span == 4);
  CHECK(o.mode_population_size == 40 && o.mode_max_generations == 200 && o.seed == 42);
  CHECK_OK(datamunge_stats_INLAMixedModelOptions_validate(&o));

  /* Option checks: the family first, then the prior controls. */
  o.family = 3;
  o.lambda_bound = -1;
  CHECK_STATUS(datamunge_stats_INLAMixedModelOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLAMixedModel: invalid family");
  o.family = DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON;
  CHECK_STATUS(datamunge_stats_INLAMixedModelOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "INLAMixedModel: invalid prior/bound controls");
  o = datamunge_stats_INLAMixedModelOptions_default();
  o.fixed_effect_prior_sd = 1e200; /* its square overflows */
  CHECK_STATUS(datamunge_stats_INLAMixedModelOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_stats_INLAMixedModelOptions_default();
  o.lambda_bound = o.lambda_diag_epsilon;
  CHECK_STATUS(datamunge_stats_INLAMixedModelOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_stats_INLAMixedModelOptions_default();
  o.log_sigma_search_radius = NAN;
  CHECK_STATUS(datamunge_stats_INLAMixedModelOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);

  /* Responses. */
  {
    const double fine[] = {0, 1, 2.5};
    const double binary[] = {0, 1, 1};
    const double counts[] = {0, 3, 7};
    const double bad[] = {1, NAN};
    CHECK_OK(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN, fine, 3));
    CHECK_OK(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL, binary, 3));
    CHECK_OK(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON, counts, 3));
    CHECK_STATUS(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL, fine, 3),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLAMixedModel: Bernoulli outcome must be zero or one");
    CHECK_STATUS(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON, fine, 3),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLAMixedModel: Poisson outcome must be a nonnegative integer");
    CHECK_STATUS(datamunge_stats_inla_mixed_model_validate_response(DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN, bad, 2),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLAMixedModel: nonfinite response");
  }

  /* Factor transforms. */
  CHECK(datamunge_stats_inla_mixed_model_lambda_count(1) == 1);
  CHECK(datamunge_stats_inla_mixed_model_lambda_count(3) == 6);
  {
    const double theta[] = {3, 4, 0, 0.5}; /* Lambda = [[3, 0], [4, 0]], log sigma 0.5 */
    double sd[2] = {0, 0}, residual = 0;
    CHECK_OK(datamunge_stats_inla_mixed_model_std_devs(theta, 4, 2, sd));
    CHECK(sd[0] == 3 && sd[1] == 4);
    CHECK_STATUS(datamunge_stats_inla_mixed_model_std_devs(theta, 2, 2, sd), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_stats_inla_mixed_model_residual_std_dev(DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN, theta, 4, 2,
                                                              &residual));
    CHECK(residual == exp(0.5));
    CHECK_STATUS(datamunge_stats_inla_mixed_model_residual_std_dev(DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON, theta, 4,
                                                                  2, &residual),
                 DATAMUNGE_LOGIC_ERROR);
    CHECK_STR(datamunge_last_error(), "INLAMixedModel::residual_std_dev: only defined for the Gaussian family");
  }
  {
    /* Two grid points of (lambda, log sigma) with weights 1/4 and 3/4. */
    const double grid[] = {1, 0, 3, log(2.0)};
    const double weights[] = {0.25, 0.75};
    double mean[2], sd[2];
    CHECK_OK(datamunge_stats_inla_mixed_model_variance_components(grid, weights, 2, 2, 1, 1, mean, sd));
    CHECK(mean[0] == 2.5 && mean[1] == 1.75);
    CHECK_NEAR(sd[0], sqrt(0.25 * 2.25 + 0.75 * 0.25), 1e-15);
    CHECK_NEAR(sd[1], sqrt(0.25 * 0.5625 + 0.75 * 0.0625), 1e-15);
    CHECK_STATUS(datamunge_stats_inla_mixed_model_variance_components(grid, weights, 2, 1, 1, 1, mean, sd),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  CHECK(datamunge_stats_inla_mixed_model_inverse_link(DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN, -2.5) == -2.5);
  CHECK(datamunge_stats_inla_mixed_model_inverse_link(DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL, 0) == 0.5);
  CHECK(datamunge_stats_inla_mixed_model_inverse_link(DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON, 0) == 1);
  CHECK(datamunge_stats_inla_mixed_model_inverse_link(9, 1) == 0);

  /* A random-intercept Gaussian fit: intercept + 2 groups, 8 rows, empirical Bayes. */
  {
    const double x[] = {1, 1, 1, 1, 1, 1, 1, 1};
    const double z[] = {1, 1, 1, 1, 1, 1, 1, 1};
    const double y[] = {1.0, 1.4, 0.8, 1.2, 3.1, 2.7, 3.3, 2.9};
    const size_t group[] = {0, 0, 0, 0, 1, 1, 1, 1};
    const size_t bad_group[] = {0, 0, 0, 0, 1, 1, 1, 2};
    double d[8 * 3];
    datamunge_bayes_INLAResult r;
    size_t i;
    o = datamunge_stats_INLAMixedModelOptions_default();
    o.strategy = DATAMUNGE_BAYES_INLA_EMPIRICAL_BAYES;
    o.mode_population_size = 8;
    o.mode_max_generations = 20;
    CHECK_OK(datamunge_stats_inla_mixed_model_fit(&o, cmat(x, 8, 1), y, cmat(z, 8, 1), group, 2, mat(d, 8, 3), &r));
    for (i = 0; i < 8; ++i) {
      CHECK(d[i * 3] == 1);
      CHECK(d[i * 3 + 1] == (i < 4 ? 1 : 0));
      CHECK(d[i * 3 + 2] == (i < 4 ? 0 : 1));
    }
    CHECK(r.latent_dim == 3 && r.theta_dim == 2 && r.grid_size == 1);
    CHECK(isnan(r.log_marginal_likelihood));
    /* The fixed intercept plus each group effect fits each group mean. */
    CHECK_NEAR(r.latent_mean[0] + r.latent_mean[1], 1.1, 0.05);
    CHECK_NEAR(r.latent_mean[0] + r.latent_mean[2], 3.0, 0.05);
    CHECK(r.theta_mean[0] >= 1e-3 && r.theta_mean[0] <= 5);
    datamunge_bayes_INLAResult_free(&r);

    CHECK_STATUS(datamunge_stats_inla_mixed_model_fit(&o, cmat(x, 8, 1), y, cmat(z, 8, 1), bad_group, 2,
                                                      mat(d, 8, 3), &r),
                 DATAMUNGE_OUT_OF_RANGE);
    CHECK_STATUS(datamunge_stats_inla_mixed_model_fit(&o, cmat(x, 8, 1), y, cmat(z, 8, 1), group, 2, mat(d, 8, 2), &r),
                 DATAMUNGE_LENGTH_ERROR);
    o.grid_points_per_dim = 4;
    o.strategy = DATAMUNGE_BAYES_INLA_GRID;
    CHECK_STATUS(datamunge_stats_inla_mixed_model_fit(&o, cmat(x, 8, 1), y, cmat(z, 8, 1), group, 2, mat(d, 8, 3), &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "INLA: grid points must be odd and at least three");
  }
  return check_finish();
}
