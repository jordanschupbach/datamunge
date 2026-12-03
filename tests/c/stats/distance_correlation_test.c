/* C tests for datamunge/stats/distance_correlation.h. */
#include <datamunge/stats/distance_correlation.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_DistanceCorrelationOptions o = {1.0, 0, 1};
  datamunge_stats_DistanceCorrelation r;
  double x[8], y[8], z[8];
  for (int i = 0; i < 8; ++i) {
    x[i] = i;
    y[i] = 3.0 * i - 2.0; /* affine in x: dcor = 1 */
    z[i] = (i * 5) % 8;
  }
  CHECK_OK(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 8, 1), &o, &r));
  CHECK(r.n == 8);
  CHECK_NEAR(r.dcor, 1.0, 1e-12);
  CHECK_NEAR(r.dcor_bias_corrected, 1.0, 1e-12);
  CHECK_NEAR(r.dvar_y, 3.0 * r.dvar_x, 1e-12);
  CHECK_NEAR(r.dcov * r.dcov, r.dvar_x * r.dvar_y, 1e-12);
  CHECK(r.t_df == 8.0 * 5.0 / 2.0 - 1.0);
  CHECK(isnan(r.permutation_p_value) && r.permutations == 0);
  /* Permutation test of a perfect relation: observed is the maximum. */
  o.permutations = 99;
  CHECK_OK(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 8, 1), &o, &r));
  CHECK(r.permutations == 99 && r.permutation_p_value > 0 && r.permutation_p_value < 0.1);
  CHECK_NEAR(r.permutation_statistic, 8 * r.dcov * r.dcov, 1e-12);
  /* Symmetry. */
  datamunge_stats_DistanceCorrelation s;
  o.permutations = 0;
  CHECK_OK(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(z, 8, 1), &o, &r));
  CHECK_OK(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(z, 8, 1), datamunge_cmat_f64_of(x, 8, 1), &o, &s));
  CHECK(r.dcor == s.dcor && r.dcov_squared_unbiased == s.dcov_squared_unbiased);
  /* Partial dcor of (x, y | z) with y affine in x is one. */
  double pd = 0;
  CHECK_OK(datamunge_stats_partial_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 8, 1),
                                                       datamunge_cmat_f64_of(z, 8, 1), 1.0, &pd));
  CHECK_NEAR(pd, 1.0, 1e-9);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 3, 1), datamunge_cmat_f64_of(y, 3, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance_correlation: need at least 4 observations");
  CHECK_STATUS(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 7, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance_correlation: samples need the same number of rows");
  o.index = 2.0;
  CHECK_STATUS(datamunge_stats_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 8, 1), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance_correlation: index must be in (0, 2)");
  y[3] = NAN;
  CHECK_STATUS(datamunge_stats_partial_distance_correlation(datamunge_cmat_f64_of(x, 8, 1), datamunge_cmat_f64_of(y, 8, 1),
                                                           datamunge_cmat_f64_of(z, 8, 1), 1.0, &pd),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "partial_distance_correlation: values must be finite");
  return check_finish();
}
