/** @file glm_family_test.c
 *  @brief Native family arithmetic and domain checks for GLM and GAM.
 */
#include "../check.h"

#include <datamunge/stats/glm_family.h>

int main(void) {
  double eta = 0;
  for (int link = DATAMUNGE_STATS_GLM_LOGIT; link <= DATAMUNGE_STATS_GLM_CLOGLOG; ++link) {
    const datamunge_stats_GLMBinomialLink selected = (datamunge_stats_GLMBinomialLink)link;
    CHECK_OK(datamunge_stats_glm_link(DATAMUNGE_STATS_GLM_BINOMIAL, .29, selected, &eta));
    CHECK_NEAR(datamunge_stats_glm_inverse_link(DATAMUNGE_STATS_GLM_BINOMIAL, eta, selected), .29, 1e-13);
    const double dw = datamunge_stats_glm_working_derivative(DATAMUNGE_STATS_GLM_BINOMIAL, eta, .29, selected);
    const double dm = datamunge_stats_glm_mean_derivative(DATAMUNGE_STATS_GLM_BINOMIAL, eta, .29, selected);
    CHECK_NEAR(dw * dm, 1, 1e-14);
  }
  CHECK_NEAR(datamunge_stats_glm_initial_mean(DATAMUNGE_STATS_GLM_BINOMIAL, 1, 1), .75, 0);
  CHECK_NEAR(datamunge_stats_glm_variance(DATAMUNGE_STATS_GLM_GAMMA, 3), 9, 0);
  CHECK_NEAR(datamunge_stats_glm_unit_deviance(DATAMUNGE_STATS_GLM_GAUSSIAN, 3, 1), 4, 0);
  CHECK_NEAR(datamunge_stats_glm_unit_deviance(DATAMUNGE_STATS_GLM_BINOMIAL, 0, .5), 2 * log(2), 1e-15);
  CHECK(datamunge_stats_binomial_deviance_part(0, 3) == 3);
  CHECK_STATUS(datamunge_stats_glm_validate_response(DATAMUNGE_STATS_GLM_POISSON, -.5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLM: poisson family requires a non-negative response, found -0.500000");
  return check_finish();
}
