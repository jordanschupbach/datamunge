/** @file mmrm_test.c
 *  @brief C tests for mixed models for repeated measures (mmrm.h). */
#include <datamunge/stats/mmrm.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Complete data, two visits, six subjects: with the visit-means design the GLS estimates are the
   * visit means and the ML covariance is the sample covariance with divisor n. */
  const double y[12] = {1, 2, 2, 3, 3, 5, 4, 4, 5, 7, 6, 6};
  const size_t subject[12] = {1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6};
  const size_t visit[12] = {7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9};
  const datamunge_stats_MMRMOptions ml = {0, 400, 1e-9};
  datamunge_stats_MMRMFit fit;
  CHECK_OK(datamunge_stats_fit_mmrm_means(y, 12, subject, 12, visit, 12, &ml, &fit));
  CHECK(fit.p == 2 && fit.q == 2 && fit.n == 12 && fit.visit_levels[0] == 7 && fit.visit_levels[1] == 9);
  CHECK(fit.status == DATAMUNGE_STATS_MMRM_CONVERGED);
  CHECK_NEAR(fit.coefficients[0], 3.5, 1e-7);
  CHECK_NEAR(fit.coefficients[1], 4.5, 1e-7);
  const double v0 = (6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25) / 6;
  CHECK_NEAR(fit.visit_covariance[0], v0, 1e-6);
  CHECK(fit.visit_covariance[1] == fit.visit_covariance[2]);
  CHECK_NEAR(fit.fitted[1], 4.5, 1e-7);
  CHECK(isfinite(fit.log_likelihood));
  double pred[1];
  const double row[2] = {1, 1};
  CHECK_OK(datamunge_stats_mmrm_predict(fit.coefficients, 2, datamunge_cmat_f64_of(row, 1, 2), pred));
  CHECK_NEAR(pred[0], 8.0, 1e-6);
  CHECK_STATUS(datamunge_stats_mmrm_predict(fit.coefficients, 2, datamunge_cmat_f64_of(row, 2, 1), pred),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mmrm: incompatible prediction design");
  datamunge_stats_MMRMFit_clear(&fit);

  /* Errors. */
  const size_t one[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_fit_mmrm_means(y, 12, one, 12, visit, 12, &ml, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mmrm: at least two subjects are needed");
  CHECK_STATUS(datamunge_stats_fit_mmrm_means(y, 12, subject, 11, visit, 12, &ml, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mmrm: response and labels must have the same nonzero length");
  const size_t same[12] = {7, 7, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9};
  CHECK_STATUS(datamunge_stats_fit_mmrm_means(y, 12, subject, 12, same, 12, &ml, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mmrm: each subject and visit require a unique row");
  const datamunge_stats_MMRMOptions bad = {1, 0, 1e-9};
  CHECK_STATUS(datamunge_stats_fit_mmrm_means(y, 12, subject, 12, visit, 12, &bad, &fit), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
