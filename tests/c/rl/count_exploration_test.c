/** @file count_exploration_test.c
 *  @brief Check density arithmetic, update ordering and independent copies. */
#include <datamunge/rl/count_exploration.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double value;
  CHECK_OK(datamunge_rl_pseudo_count(.2, 3. / 11, &value));
  CHECK_NEAR(value, 2, 1e-12);
  CHECK_OK(datamunge_rl_pseudo_count(.2, .2, &value));
  CHECK(value == INFINITY);
  CHECK_STATUS(datamunge_rl_pseudo_count(.2, 1, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rho < rho_after = 1 has no consistent pseudo-count");
  CHECK_OK(datamunge_rl_count_bonus(99, 1, &value));
  CHECK(value == .1);
  CHECK_STATUS(datamunge_rl_count_bonus(-1, 1, &value), DATAMUNGE_INVALID_ARGUMENT);

  const int32_t                  cardinalities[] = {2, 3};
  const int32_t                  indices[]       = {2, 1};
  const datamunge_cvec_i32       features        = {indices + 1, 2, -1};
  datamunge_rl_FactorizedDensity density, copy;
  CHECK_OK(
      datamunge_rl_FactorizedDensity_init(&density, datamunge_cvec_i32_of(cardinalities, 2), .5));
  CHECK_OK(datamunge_rl_FactorizedDensity_probability(&density, features, &value));
  CHECK(value == .5 * (1. / 3));
  CHECK_OK(datamunge_rl_FactorizedDensity_copy(&copy, &density));
  CHECK_OK(datamunge_rl_FactorizedDensity_observe(&copy, features, &value));
  const double after = .75 * (1.5 / 2.5);
  CHECK_NEAR(value, ((1. / 6) * (1 - after)) / (after - 1. / 6), 1e-15);
  CHECK_OK(datamunge_rl_FactorizedDensity_probability(&density, features, &value));
  CHECK(value == .5 * (1. / 3));
  const int32_t invalid[] = {1, 3};
  CHECK_STATUS(
      datamunge_rl_FactorizedDensity_observe(&copy, datamunge_cvec_i32_of(invalid, 2), &value),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_rl_FactorizedDensity_probability(&copy, features, &value));
  CHECK(value == after);
  datamunge_rl_FactorizedDensity_free(&density);
  datamunge_rl_FactorizedDensity_free(&copy);
  datamunge_rl_FactorizedDensity_free(&copy);

  /* Validation after recoding can reject 1.0, but the valid observation is already learned. */
  const int32_t            category = 0;
  const datamunge_cvec_i32 single   = datamunge_cvec_i32_of(&category, 1);
  CHECK_OK(datamunge_rl_FactorizedDensity_init(
      &density, datamunge_cvec_i32_of(cardinalities, 1), DBL_MIN));
  CHECK_STATUS(
      datamunge_rl_FactorizedDensity_observe(&density, single, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rho < rho_after = 1 has no consistent pseudo-count");
  CHECK_OK(datamunge_rl_FactorizedDensity_probability(&density, single, &value));
  CHECK(value == 1.);
  datamunge_rl_FactorizedDensity_free(&density);
  return check_finish();
}
