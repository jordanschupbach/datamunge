/** @file evidence_test.c
 *  @brief C tests for datamunge/bayes/evidence.h. */
#include <datamunge/bayes/evidence.h>

#include "../check.h"

int main(void) {
  /* Target = 2 x proposal (log ratio log 2 everywhere): the bridge is exact at log 2. */
  const datamunge_bayes_BridgeLogDensities post[2] = {{-3.0 + 0.6931471805599453, -3.0}, {-1.0 + 0.6931471805599453, -1.0}};
  const datamunge_bayes_BridgeLogDensities prop[1] = {{-4.0 + 0.6931471805599453, -4.0}};
  datamunge_bayes_BridgeSamplingResult r;
  CHECK_OK(datamunge_bayes_bridge_sampling(post, 2, prop, 1, 1e-10, 1000, &r));
  CHECK_NEAR(r.log_evidence, 0.6931471805599453, 1e-12);
  CHECK(r.converged == 1 && r.iterations >= 1);
  CHECK_NEAR(r.overlap, 1.0, 1e-12);
  CHECK_NEAR(r.posterior_weight_ess, 2.0, 1e-12);
  CHECK_NEAR(r.proposal_weight_ess, 1.0, 1e-12);

  const datamunge_bayes_BridgeLogDensities bad[1] = {{NAN, -1.0}};
  CHECK_STATUS(datamunge_bayes_bridge_sampling(bad, 1, prop, 1, 1e-10, 1000, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bridge_sampling: invalid log density on a draw");
  const datamunge_bayes_BridgeLogDensities disjoint[1] = {{-1.0, -INFINITY}};
  CHECK_STATUS(datamunge_bayes_bridge_sampling(disjoint, 1, prop, 1, 1e-10, 1000, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "bridge_sampling: each sample needs observed support overlap");
  CHECK_STATUS(datamunge_bayes_bridge_sampling(post, 2, prop, 0, 1e-10, 1000, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bridge_sampling: samples and iteration controls must be valid");
  CHECK_STATUS(datamunge_bayes_bridge_sampling(post, 2, prop, 1, 0.0, 1000, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Linear mean log likelihood with constant variance: the correction vanishes. */
  const datamunge_bayes_PowerPosteriorRung ladder[2] = {{0, -3, 2}, {1, -1, 2}};
  datamunge_bayes_ThermodynamicIntegrationResult t;
  CHECK_OK(datamunge_bayes_thermodynamic_integration(ladder, 2, &t));
  CHECK(t.log_evidence == -2.0 && t.trapezoidal == -2.0 && t.discretization_error == 0.0);
  const datamunge_bayes_PowerPosteriorRung curved[2] = {{0, 0, 0}, {1, 1, 2}};
  CHECK_OK(datamunge_bayes_thermodynamic_integration(curved, 2, &t));
  CHECK_NEAR(t.log_evidence, 1.0 / 3.0, 1e-15); /* 0.5 - 2/12 */
  CHECK_NEAR(t.discretization_error, 1.0 / 6.0, 1e-15);
  const datamunge_bayes_PowerPosteriorRung open[2] = {{0, 0, 0}, {0.5, 1, 2}};
  CHECK_STATUS(datamunge_bayes_thermodynamic_integration(open, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "thermodynamic_integration: ladder must span zero to one");
  const datamunge_bayes_PowerPosteriorRung neg[2] = {{0, 0, -1}, {1, 1, 2}};
  CHECK_STATUS(datamunge_bayes_thermodynamic_integration(neg, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "thermodynamic_integration: invalid log-likelihood moments");
  const datamunge_bayes_PowerPosteriorRung flat[3] = {{0, 0, 0}, {0, 1, 2}, {1, 1, 2}};
  CHECK_STATUS(datamunge_bayes_thermodynamic_integration(flat, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "thermodynamic_integration: temperatures must strictly increase");
  const datamunge_bayes_PowerPosteriorRung huge[2] = {{0, 1.7e308, 0}, {1, 1.7e308, 0}};
  CHECK_OK(datamunge_bayes_thermodynamic_integration(huge, 2, &t)); /* long double keeps it in range */
  CHECK(t.log_evidence == 1.7e308);

  const double temps[2] = {0, 1};
  const double d0[2] = {-4, -2}, d1[2] = {-2, 0};
  const double* rows[2] = {d0, d1};
  const size_t sizes[2] = {2, 2};
  CHECK_OK(datamunge_bayes_thermodynamic_integration_draws(temps, 2, rows, sizes, 2, &t));
  CHECK(t.log_evidence == -2.0);
  CHECK_STATUS(datamunge_bayes_thermodynamic_integration_draws(temps, 2, rows, sizes, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "thermodynamic_integration: provide draws for every temperature");
  const size_t short_sizes[2] = {2, 1};
  CHECK_STATUS(datamunge_bayes_thermodynamic_integration_draws(temps, 2, rows, short_sizes, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "thermodynamic_integration: each rung needs at least two finite draws");
  return check_finish();
}
