/** @file covariance_shrinkage_test.c
 *  @brief C tests for stats/covariance_shrinkage.h (spherical data, invariants, errors). */
#include "../check.h"

#include <datamunge/stats/covariance_shrinkage.h>

int main(void) {
  datamunge_stats_CovarianceShrinkageResult r = {0, 0, 0, 0, 0};
  /* Four points with a diagonal covariance diag(1, 1) (divided by n): already spherical. */
  const double sph[8] = {1, 0, -1, 0, 0, 1, 0, -1};
  const double cor[10] = {1, 2, 2, 4, 3, 6, 4, 8.5, 5, 9.5};
  const double bad[4] = {1, 2, 3, NAN};

  CHECK_OK(datamunge_stats_ledoit_wolf_covariance(datamunge_cmat_f64_of(sph, 4, 2), 0, &r));
  CHECK(r.p == 2);
  CHECK_NEAR(r.target_variance, 0.5, 1e-15);
  CHECK_NEAR(r.covariance[0], 0.5, 1e-15);
  CHECK(r.covariance[1] == 0 && r.covariance[2] == 0);
  CHECK(r.shrinkage == 1.0); /* zero spread to the target */
  CHECK(r.location[0] == 0 && r.location[1] == 0);
  datamunge_stats_CovarianceShrinkageResult_clear(&r);

  CHECK_OK(datamunge_stats_oracle_approximating_covariance(datamunge_cmat_f64_of(cor, 5, 2), 0, &r));
  CHECK(r.shrinkage > 0 && r.shrinkage <= 1);
  CHECK(r.covariance[1] == r.covariance[2]);
  CHECK_NEAR(r.location[0], 3, 1e-15);
  CHECK_NEAR(r.location[1], 6, 1e-15);
  /* The trace is preserved by spherical shrinkage. */
  CHECK_NEAR(r.covariance[0] + r.covariance[3], 2 * r.target_variance, 1e-12);
  datamunge_stats_CovarianceShrinkageResult_clear(&r);

  CHECK_OK(datamunge_stats_ledoit_wolf_covariance(datamunge_cmat_f64_of(cor, 5, 2), 1, &r));
  CHECK(r.location[0] == 0 && r.shrinkage >= 0 && r.shrinkage <= 1);
  datamunge_stats_CovarianceShrinkageResult_clear(&r);

  CHECK_STATUS(datamunge_stats_ledoit_wolf_covariance(datamunge_cmat_f64_of(bad, 2, 2), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical covariance: invalid or insufficient data");
  CHECK_STATUS(datamunge_stats_oracle_approximating_covariance(datamunge_cmat_f64_of(cor, 1, 2), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  {
    const double huge[4] = {1e300, -1e300, -1e300, 1e300};
    CHECK_STATUS(datamunge_stats_ledoit_wolf_covariance(datamunge_cmat_f64_of(huge, 2, 2), 0, &r), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "covariance shrinkage: fitted covariance exceeds double precision range");
  }
  datamunge_stats_CovarianceShrinkageResult_clear(NULL);
  return check_finish();
}
