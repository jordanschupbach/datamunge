/** @file grid_posterior_test.c
 *  @brief C tests for midpoint-rule grid posterior quadrature (grid_posterior.h). */
#include "../check.h"

#include <datamunge/bayes/grid_posterior.h>

/** @brief Independent normal log density N(1, 1) x N(-2, 0.5^2), normalised. */
static datamunge_status normal_ld(void* self, const double* x, size_t n, double* value) {
  const double log_2pi = 1.8378770664093453;
  double s = -0.5 * (x[0] - 1.0) * (x[0] - 1.0) - 0.5 * log_2pi;
  (void)self;
  if (n > 1) s += -0.5 * (x[1] + 2.0) * (x[1] + 2.0) / 0.25 - 0.5 * log_2pi - log(0.5);
  *value = s;
  return DATAMUNGE_OK;
}

/** @brief Log density that is -inf everywhere. */
static datamunge_status nowhere(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)x;
  (void)n;
  *value = -INFINITY;
  return DATAMUNGE_OK;
}

/** @brief Counts calls; fails on the fourth. */
static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  (void)x;
  (void)n;
  if (++*(int*)self == 4) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "density failed");
  *value = 0.0;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_ArbitraryFunction f = {NULL, normal_ld};
  datamunge_bayes_GridPosterior g;
  double lo1[1] = {-9.0}, hi1[1] = {11.0}, lo2[2] = {-9.0, -7.0}, hi2[2] = {11.0, 3.0};
  int calls = 0;
  size_t i;
  double mass = 0.0;

  CHECK_OK(datamunge_bayes_grid_posterior(&f, lo1, 1, hi1, 1, 2000, &g));
  CHECK(g.dim == 1 && g.points == 2000 && g.joint_density == NULL);
  CHECK_NEAR(g.log_evidence, 0.0, 1e-6);
  CHECK_NEAR(g.mean[0], 1.0, 1e-9);
  CHECK_NEAR(g.sd[0], 1.0, 1e-4);
  CHECK_NEAR(g.covariance[0], g.sd[0] * g.sd[0], 1e-15);
  CHECK(g.edge_mass < 1e-15);
  CHECK_NEAR(g.marginal_grid[0], -9.0 + 0.005, 1e-12);
  for (i = 0; i < g.points; ++i) mass += g.marginal_density[i] * 0.01;
  CHECK_NEAR(mass, 1.0, 1e-12);
  datamunge_bayes_GridPosterior_free(&g);
  CHECK(g.mean == NULL);
  datamunge_bayes_GridPosterior_free(NULL);

  CHECK_OK(datamunge_bayes_grid_posterior(&f, lo2, 2, hi2, 2, 200, &g));
  CHECK(g.joint_density != NULL);
  CHECK_NEAR(g.log_evidence, 0.0, 1e-3);
  CHECK_NEAR(g.mean[0], 1.0, 1e-6);
  CHECK_NEAR(g.mean[1], -2.0, 1e-6);
  CHECK_NEAR(g.sd[1], 0.5, 1e-3);
  CHECK_NEAR(g.covariance[1], 0.0, 1e-9);
  CHECK(g.covariance[1] == g.covariance[2]);
  mass = 0.0;
  for (i = 0; i < 200 * 200; ++i) mass += g.joint_density[i] * 0.1 * 0.05;
  CHECK_NEAR(mass, 1.0, 1e-12);
  datamunge_bayes_GridPosterior_free(&g);

  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo1, 0, hi1, 0, 10, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_posterior: lower and upper must match and be non-empty");
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo2, 2, hi2, 1, 10, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo1, 1, hi1, 1, 2, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_posterior: need at least 3 points per coordinate");
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, hi1, 1, lo1, 1, 10, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_posterior: upper must exceed lower");
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo2, 2, hi2, 2, 7072, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_posterior: grid has more than 5e7 cells");
  f.evaluate = nowhere;
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo1, 1, hi1, 1, 10, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_posterior: log density is not finite anywhere on the grid");
  f.evaluate = failing;
  f.self = &calls;
  CHECK_STATUS(datamunge_bayes_grid_posterior(&f, lo1, 1, hi1, 1, 10, &g), DATAMUNGE_RUNTIME_ERROR);
  CHECK(calls == 4);
  return check_finish();
}
