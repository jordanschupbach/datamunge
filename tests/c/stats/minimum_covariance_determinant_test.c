/** @file minimum_covariance_determinant_test.c
 *  @brief C tests for the minimum covariance determinant (minimum_covariance_determinant.h). */
#include <datamunge/stats/minimum_covariance_determinant.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Nine clean points on a cloud plus one gross outlier: the outlier is excluded from the support
   * and from the reweighted rows, and gets the largest distance. */
  const double x[20] = {0.1, 0.2, -0.3, 0.1, 0.4, -0.2, -0.1, -0.4, 0.2, 0.3,
                        -0.2, 0.0, 0.3, -0.1, 0.0, 0.4, -0.4, 0.2, 50, 50};
  datamunge_stats_MCDOptions o = {0, 25000, 128, 50, 0.975, 5489};
  datamunge_stats_MCDResult r;
  CHECK_OK(datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64_of(x, 10, 2), &o, &r));
  CHECK(r.p == 2 && r.n == 10 && r.support_count == 6 && r.exact_search && r.converged);
  for (size_t i = 0; i < r.support_count; ++i) CHECK(r.support[i] != 9);
  for (size_t i = 0; i < r.reweighted_count; ++i) CHECK(r.reweighted_rows[i] != 9);
  for (size_t i = 0; i < 9; ++i) CHECK(r.squared_distances[i] < r.squared_distances[9]);
  CHECK(fabs(r.location[0]) < 0.5 && fabs(r.location[1]) < 0.5);
  CHECK(r.covariance[1] == r.covariance[2] && r.covariance[0] > 0);
  datamunge_stats_MCDResult_clear(&r);

  /* The FAST-MCD path reproduces the same support here. */
  o.exact_subset_limit = 0;
  CHECK_OK(datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64_of(x, 10, 2), &o, &r));
  CHECK(!r.exact_search);
  for (size_t i = 0; i < r.support_count; ++i) CHECK(r.support[i] != 9);
  datamunge_stats_MCDResult_clear(&r);

  /* Errors. */
  o.support_size = 2;
  CHECK_STATUS(datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64_of(x, 10, 2), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "minimum covariance determinant: support must exceed dimension and fit the sample");
  o.support_size = 0;
  const double flat[6] = {1, 0, 1, 1, 1, 2};
  CHECK_STATUS(datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64_of(flat, 3, 2), &o, &r),
               DATAMUNGE_DOMAIN_ERROR);
  o.reweight_probability = 1;
  CHECK_STATUS(datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64_of(x, 10, 2), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
