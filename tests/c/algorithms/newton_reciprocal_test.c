/** @file newton_reciprocal_test.c
 *  @brief C tests for the reciprocal Newton iteration. */
#include <datamunge/algorithms/newton_reciprocal.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_NewtonReciprocalStep s;
  CHECK_OK(datamunge_algorithms_newton_reciprocal_step(4.0, 0.2, &s));
  CHECK(s.product == 0.8 && s.factor == 2.0 - 0.8);
  CHECK_NEAR(s.after, 0.24, 1e-15);
  CHECK(s.residual_before == fma(-4.0, 0.2, 1.0));
  CHECK_OK(datamunge_algorithms_newton_reciprocal_step(4.0, 0.25, &s));
  CHECK(s.after == 0.25 && s.residual_after == 0); /* fixed point */
  datamunge_algorithms_NewtonReciprocalStep steps[6];
  double final_value, r0;
  CHECK_OK(datamunge_algorithms_newton_reciprocal_trace(3.0, 0.3, 6, 0, steps, &final_value, &r0));
  CHECK_NEAR(final_value, 1.0 / 3.0, 1e-16);
  CHECK_NEAR(r0, 0.1, 1e-15);
  CHECK(fabs(steps[5].residual_after) <= fabs(steps[0].residual_before));
  CHECK_STATUS(datamunge_algorithms_newton_reciprocal_trace(3.0, 0.3, 6, 9, steps, &final_value, &r0),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reciprocal Newton: complete history geometry/quota");
  CHECK_STATUS(datamunge_algorithms_newton_reciprocal_trace(-3.0, 0.3, 6, 0, steps, &final_value, &r0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reciprocal Newton: complete input domain");
  CHECK_STATUS(datamunge_algorithms_newton_reciprocal_step(0.0, 1.0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_newton_reciprocal_step(1e300, 1e300, &s), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "reciprocal Newton: nonfinite update");
  return check_finish();
}
