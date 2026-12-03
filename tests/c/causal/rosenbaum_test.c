/** @file rosenbaum_test.c
 *  @brief C tests for Rosenbaum sensitivity bounds. */
#include <datamunge/causal/rosenbaum.h>
#include <math.h>
#include "../check.h"

static datamunge_status sign_p(double gamma, double* p, void* user) {
  (void)user;
  datamunge_causal_RosenbaumBound b;
  DATAMUNGE_TRY(datamunge_causal_rosenbaum_sign_test(30, 5, gamma, &b));
  *p = b.p_upper;
  return DATAMUNGE_OK;
}

static datamunge_status failing(double gamma, double* p, void* user) {
  (void)gamma;
  (void)p;
  (void)user;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "stop");
}

int main(void) {
  const double d[10] = {1.2, 0.8, -0.3, 2.1, 0.5, 1.7, 0.9, -0.1, 1.4, 0.6};
  datamunge_causal_RosenbaumBound b;
  CHECK_OK(datamunge_causal_rosenbaum_wilcoxon(d, 10, 1.0, &b));
  CHECK(b.statistic == 52 && b.expectation == 27.5);
  CHECK_NEAR(b.p_upper, b.p_lower, 0);
  CHECK_OK(datamunge_causal_rosenbaum_wilcoxon(d, 10, 3.0, &b));
  CHECK(b.p_upper > b.p_lower);
  const double ties[4] = {1, -1, 0, 2};
  CHECK_OK(datamunge_causal_rosenbaum_wilcoxon(ties, 4, 1.0, &b));
  CHECK(b.statistic == 4.5); /* ranks 1.5, 1.5, 3 */
  const double zeros[2] = {0, 0};
  CHECK_STATUS(datamunge_causal_rosenbaum_wilcoxon(zeros, 2, 1.0, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rosenbaum_wilcoxon: no nonzero differences");
  CHECK_STATUS(datamunge_causal_rosenbaum_wilcoxon(d, 10, 0.5, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rosenbaum_wilcoxon: gamma must be finite and at least 1");

  CHECK_OK(datamunge_causal_rosenbaum_sign_test(12, 3, 1.0, &b));
  CHECK_NEAR(b.p_upper, 0.0176, 1e-4);
  CHECK(isnan(b.deviate));
  CHECK_STATUS(datamunge_causal_rosenbaum_sign_test(0, 0, 1.0, &b), DATAMUNGE_INVALID_ARGUMENT);

  const double y[12] = {3.1, 2.0, 2.4, 2.6, 4.0, 2.9, 1.9, 1.1, 3.3, 2.2, 2.8, 1.5};
  CHECK_OK(datamunge_causal_rosenbaum_m_test(y, 6, 2, 1.0, NULL, &b));
  CHECK(b.p_upper < 0.05);
  datamunge_causal_MTestOptions o = datamunge_causal_MTestOptions_default();
  CHECK(o.trim == 2.5 && o.scale_quantile == 0.5);
  o.inner = -1;
  CHECK_STATUS(datamunge_causal_rosenbaum_m_test(y, 6, 2, 1.0, &o, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rosenbaum_m_test: bad options");
  CHECK_STATUS(datamunge_causal_rosenbaum_m_test(y, 12, 1, 1.0, NULL, &b), DATAMUNGE_INVALID_ARGUMENT);
  const double miss[4] = {1, NAN, 2, NAN};
  CHECK_STATUS(datamunge_causal_rosenbaum_m_test(miss, 2, 2, 1.0, NULL, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rosenbaum_m_test: no set with a control");

  double g = 0;
  CHECK_OK(datamunge_causal_rosenbaum_sensitivity_value(sign_p, NULL, 0.05, 1000.0, &g));
  CHECK(g > 2 && g < 4);
  CHECK_STATUS(datamunge_causal_rosenbaum_sensitivity_value(failing, NULL, 0.05, 1000.0, &g), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STATUS(datamunge_causal_rosenbaum_sensitivity_value(sign_p, NULL, 1.5, 1000.0, &g), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_causal_rosenbaum_amplify(2.0, 3.0, &g));
  CHECK_NEAR(g, 5.0, 1e-15);
  CHECK_STATUS(datamunge_causal_rosenbaum_amplify(2.0, 2.0, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rosenbaum_amplify: need 1 < gamma < lambda");
  return check_finish();
}
