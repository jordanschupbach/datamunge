/** @file evalue_test.c
 *  @brief C tests for datamunge/causal/evalue.h. */
#include <datamunge/causal/evalue.h>

#include "../check.h"

int main(void) {
  double b = 0;
  CHECK_OK(datamunge_causal_bias_factor(2.25, 2.5, &b));
  CHECK_NEAR(b, 1.5, 1e-15);
  CHECK_OK(datamunge_causal_bias_factor(1.0, 7.0, &b));
  CHECK(b == 1.0);
  CHECK_STATUS(datamunge_causal_bias_factor(0.5, 2.0, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bias_factor: risk ratios must be finite and at least 1");
  CHECK_STATUS(datamunge_causal_bias_factor(INFINITY, 2.0, &b), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_causal_EValue e;
  CHECK_OK(datamunge_causal_e_value(3.9, 1.8, 8.7, &e));
  CHECK_NEAR(e.point, 3.9 + sqrt(3.9 * 2.9), 1e-12);
  CHECK_NEAR(e.limit, 1.8 + sqrt(1.8 * 0.8), 1e-12);
  CHECK_OK(datamunge_causal_e_value(2.0, 0.9, 3.0, &e)); /* interval contains 1 */
  CHECK(e.limit == 1.0);
  CHECK_OK(datamunge_causal_e_value(0.5, NAN, NAN, &e)); /* inverted, no limits */
  CHECK_NEAR(e.point, 2.0 + sqrt(2.0), 1e-15);
  CHECK(isnan(e.limit));
  CHECK_OK(datamunge_causal_e_value(0.5, NAN, 0.8, &e)); /* upper limit closer to 1 */
  CHECK_NEAR(e.limit, 1.25 + sqrt(1.25 * 0.25), 1e-15);
  CHECK_OK(datamunge_causal_e_value(1.0, NAN, NAN, &e));
  CHECK(e.point == 1.0);

  CHECK_STATUS(datamunge_causal_e_value(0.0, NAN, NAN, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "e_value: risk ratio must be positive and finite");
  CHECK_STATUS(datamunge_causal_e_value(2.0, 2.5, NAN, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "e_value: limits must be positive and bracket the estimate");
  CHECK_STATUS(datamunge_causal_e_value(2.0, NAN, 1.5, &e), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
