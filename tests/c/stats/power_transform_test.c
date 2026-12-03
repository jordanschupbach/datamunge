/** @file power_transform_test.c
 *  @brief C tests of Box-Cox and Yeo-Johnson transforms. */
#include "../check.h"

#include <datamunge/stats/power_transform.h>

#include <math.h>

int main(void) {
  const double lognormal[] = {0.2, 0.5, 0.8, 1.0, 1.4, 2.0, 2.9, 4.4, 7.0, 12.0};
  const double mixed[] = {-2.0, -0.5, 0.0, 0.3, 1.0, 2.5, 4.0};
  const double same[] = {3, 3, 3};
  datamunge_stats_FittedPowerTransform t, bc = {DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_BOX_COX, 0.0, 0, 0};
  double v = 0, back = 0;

  CHECK_OK(datamunge_stats_FittedPowerTransform_apply(&bc, exp(1.0), &v));
  CHECK_NEAR(v, 1.0, 1e-15);
  bc.lambda = 2.0;
  CHECK_OK(datamunge_stats_FittedPowerTransform_apply(&bc, 3.0, &v));
  CHECK_NEAR(v, 4.0, 1e-15);
  CHECK_OK(datamunge_stats_FittedPowerTransform_inverse(&bc, 4.0, &back));
  CHECK_NEAR(back, 3.0, 1e-15);

  CHECK_OK(datamunge_stats_fit_box_cox(lognormal, 10, -5, 5, &t));
  CHECK(t.family == DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_BOX_COX);
  CHECK(fabs(t.lambda) < 0.5);
  CHECK(!t.at_search_limit);
  CHECK(isfinite(t.profile_log_likelihood));
  CHECK_OK(datamunge_stats_FittedPowerTransform_apply(&t, 2.0, &v));
  CHECK_OK(datamunge_stats_FittedPowerTransform_inverse(&t, v, &back));
  CHECK_NEAR(back, 2.0, 1e-12);

  CHECK_OK(datamunge_stats_fit_yeo_johnson(mixed, 7, -5, 5, &t));
  CHECK(t.family == DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_YEO_JOHNSON);
  CHECK_OK(datamunge_stats_FittedPowerTransform_apply(&t, -1.5, &v));
  CHECK(v < 0);
  CHECK_OK(datamunge_stats_FittedPowerTransform_inverse(&t, v, &back));
  CHECK_NEAR(back, -1.5, 1e-12);

  CHECK_STATUS(datamunge_stats_fit_box_cox(mixed, 7, -5, 5, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power transform: need distinct observations, all positive for Box–Cox");
  CHECK_STATUS(datamunge_stats_fit_yeo_johnson(same, 3, -5, 5, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_fit_yeo_johnson(mixed, 7, 5, -5, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power transform: search bounds must be finite and increasing");
  CHECK_STATUS(datamunge_stats_FittedPowerTransform_apply(&bc, -1.0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power transform: invalid observation");
  bc.lambda = 400;
  CHECK_STATUS(datamunge_stats_FittedPowerTransform_apply(&bc, 1e10, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "power transform: result exceeds the finite double range");
  bc.lambda = 2;
  CHECK_STATUS(datamunge_stats_FittedPowerTransform_inverse(&bc, -1.0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power transform: value is outside the inverse domain");
  return check_finish();
}
