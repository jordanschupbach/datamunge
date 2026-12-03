/* C tests for datamunge/stats/spatial_autocorrelation.h. */
#include <datamunge/stats/spatial_autocorrelation.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const double pts[] = {0, 1, 3, 7};
  const datamunge_cmat_f64 c = datamunge_cmat_f64_of(pts, 4, 1);
  double* w = NULL;
  CHECK_OK(datamunge_stats_knn_weights(c, 1, &w));
  CHECK(w[0 * 4 + 1] == 1 && w[1 * 4 + 0] == 1 && w[2 * 4 + 1] == 1 && w[3 * 4 + 2] == 1);
  double sum = 0;
  for (int i = 0; i < 16; ++i) sum += w[i];
  CHECK(sum == 4);
  datamunge_free(w);
  CHECK_STATUS(datamunge_stats_knn_weights(c, 4, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knn_weights: k must be in [1, n)");
  const double bad[] = {0, NAN};
  CHECK_STATUS(datamunge_stats_knn_weights(datamunge_cmat_f64_of(bad, 2, 1), 1, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knn_weights: coordinates must be finite and nonempty");

  CHECK_OK(datamunge_stats_distance_band_weights(c, 0, 2, &w));
  CHECK(w[1] == 1 && w[4] == 1 && w[1 * 4 + 2] == 1 && w[2 * 4 + 1] == 1 && w[2] == 0 && w[0] == 0);
  datamunge_free(w);
  CHECK_STATUS(datamunge_stats_distance_band_weights(c, 2, 2, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance_band_weights: need 0 <= lower < upper");

  /* Path contiguity on four locations. */
  const double path[] = {0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0};
  const datamunge_cmat_f64 pw = datamunge_cmat_f64_of(path, 4, 4);
  CHECK_OK(datamunge_stats_row_standardize(pw, &w));
  CHECK(w[1] == 1 && w[4] == 0.5 && w[6] == 0.5);
  datamunge_free(w);
  const double neg[] = {0, -1, 1, 0};
  CHECK_STATUS(datamunge_stats_row_standardize(datamunge_cmat_f64_of(neg, 2, 2), &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "row_standardize: weights must be nonnegative");

  const double x[] = {1, 2, 3, 4};
  datamunge_stats_SpatialAutocorrelationOptions o = {true, DATAMUNGE_STATS_SPATIAL_POSITIVE, 0, 1};
  datamunge_stats_SpatialAutocorrelationTest t;
  CHECK_OK(datamunge_stats_morans_i(x, 4, pw, &o, &t));
  CHECK_NEAR(t.statistic, 1.0 / 3.0, 1e-15);
  CHECK_NEAR(t.expectation, -1.0 / 3.0, 1e-15);
  CHECK(t.z > 0 && t.p_value < 0.5 && isnan(t.permutation_p_value) && isnan(t.permutation_sd));
  CHECK_OK(datamunge_stats_gearys_c(x, 4, pw, &o, &t));
  CHECK_NEAR(t.statistic, 0.3, 1e-15);
  CHECK(t.expectation == 1 && t.z > 0);
  o.permutations = 99;
  o.alternative = DATAMUNGE_STATS_SPATIAL_TWO_SIDED;
  CHECK_OK(datamunge_stats_morans_i(x, 4, pw, &o, &t));
  CHECK(t.permutation_p_value > 0 && t.permutation_p_value <= 1 && isfinite(t.permutation_sd));
  datamunge_stats_SpatialAutocorrelationTest t2;
  CHECK_OK(datamunge_stats_morans_i(x, 4, pw, &o, &t2));
  CHECK(t.permutation_mean == t2.permutation_mean); /* reproducible for a seed */
  const double flat[] = {2, 2, 2, 2};
  CHECK_STATUS(datamunge_stats_morans_i(flat, 4, pw, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial autocorrelation: values are constant");
  CHECK_STATUS(datamunge_stats_morans_i(x, 3, pw, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial autocorrelation: need four or more values and an n-by-n weight matrix");

  datamunge_stats_LocalStatisticOptions lo = {true, DATAMUNGE_STATS_SPATIAL_TWO_SIDED, 0, 1};
  datamunge_stats_LocalStatistic* ls = NULL;
  CHECK_OK(datamunge_stats_local_morans_i(x, 4, pw, &lo, &ls));
  double total = 0;
  for (int i = 0; i < 4; ++i) total += ls[i].statistic;
  CHECK_NEAR(total, 2.0, 1e-14); /* sum z_i lag_i / m2 = 2.5 / 1.25 */
  CHECK(ls[0].quadrant == DATAMUNGE_STATS_LISA_LOW_LOW && ls[3].quadrant == DATAMUNGE_STATS_LISA_HIGH_HIGH);
  CHECK(isnan(ls[0].permutation_p_value));
  datamunge_free(ls);
  lo.permutations = 50;
  CHECK_OK(datamunge_stats_local_getis_ord(x, 4, pw, false, &lo, &ls));
  CHECK_NEAR(ls[0].statistic, 2.0 / 9.0, 1e-15); /* neighbour 2 over the others' total 9 */
  CHECK(ls[0].permutation_p_value > 0 && ls[0].permutation_p_value <= 1);
  datamunge_free(ls);
  const double diag[] = {1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0};
  CHECK_STATUS(datamunge_stats_local_getis_ord(x, 4, datamunge_cmat_f64_of(diag, 4, 4), false, &lo, &ls),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "local statistic: the weight diagonal must be zero");
  CHECK_OK(datamunge_stats_local_getis_ord(x, 4, datamunge_cmat_f64_of(diag, 4, 4), true, &lo, &ls));
  CHECK_NEAR(ls[0].statistic, 3.0 / 10.0, 1e-15); /* G*: (x0 + x1) / total */
  datamunge_free(ls);
  return check_finish();
}
