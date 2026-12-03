/** @file polychoric_test.c
 *  @brief C tests for tetrachoric and polychoric correlations. */
#include <datamunge/stats/polychoric.h>

#include "../check.h"

int main(void) {
  double v = 0;
  CHECK_OK(datamunge_stats_bivariate_normal_cdf(0, 0, 0, &v));
  CHECK_NEAR(v, 0.25, 1e-15);
  CHECK_OK(datamunge_stats_bivariate_normal_cdf(0, 0, 0.5, &v));
  CHECK_NEAR(v, 0.25 + asin(0.5) / (2 * 3.141592653589793), 1e-12); /* Sheppard's formula */
  CHECK_OK(datamunge_stats_bivariate_normal_cdf(0, 0, -0.95, &v));
  CHECK_NEAR(v, 0.25 + asin(-0.95) / (2 * 3.141592653589793), 1e-12);
  CHECK_OK(datamunge_stats_bivariate_normal_cdf(INFINITY, 0, 0.3, &v));
  CHECK_NEAR(v, 0.5, 1e-15);
  CHECK_STATUS(datamunge_stats_bivariate_normal_cdf(0, 0, 1.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bivariate_normal_cdf: arguments must be numbers and |rho| <= 1");

  /* A symmetric 2 x 2 table with no association: rho = 0, thresholds 0. */
  datamunge_stats_PolychoricOptions o = datamunge_stats_PolychoricOptions_default();
  datamunge_stats_PolychoricCorrelation r;
  CHECK_OK(datamunge_stats_tetrachoric_correlation(25, 25, 25, 25, &o, &r));
  CHECK_NEAR(r.rho, 0, 1e-10);
  CHECK_NEAR(r.row_thresholds[0], 0, 1e-15);
  CHECK(r.rows == 2 && r.columns == 2 && r.df == 0 && isnan(r.p_value) && r.converged);
  CHECK(r.row_threshold_se == NULL);
  datamunge_stats_PolychoricCorrelation_clear(&r);
  /* Positive association. */
  CHECK_OK(datamunge_stats_tetrachoric_correlation(40, 10, 10, 40, &o, &r));
  CHECK(r.rho > 0.7 && r.lower < r.rho && r.rho < r.upper);
  datamunge_stats_PolychoricCorrelation_clear(&r);

  const double t0[] = {10, 5, 1}, t1[] = {4, 10, 6}, t2[] = {1, 5, 12};
  datamunge_cvec_f64 rows[3] = {datamunge_cvec_f64_of(t0, 3), datamunge_cvec_f64_of(t1, 3), datamunge_cvec_f64_of(t2, 3)};
  o.estimator = DATAMUNGE_STATS_POLYCHORIC_MAXIMUM_LIKELIHOOD;
  CHECK_OK(datamunge_stats_polychoric_correlation(rows, 3, &o, &r));
  CHECK(r.rho > 0.5 && r.n == 54 && r.df == 3 && r.row_threshold_se != NULL);
  CHECK(r.row_thresholds[0] < r.row_thresholds[1]);
  datamunge_stats_PolychoricCorrelation_clear(&r);

  const int x[] = {1, 1, 2, 2, 3, 3}, y[] = {5, 5, 5, 7, 7, 7};
  o = datamunge_stats_PolychoricOptions_default();
  CHECK_OK(datamunge_stats_polychoric_correlation_codes(x, 6, y, 6, &o, &r));
  CHECK(r.rows == 3 && r.columns == 2 && r.rho > 0);
  datamunge_stats_PolychoricCorrelation_clear(&r);
  CHECK_STATUS(datamunge_stats_polychoric_correlation_codes(x, 6, y, 5, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polychoric_correlation: x and y need the same length");
  const double bad[] = {1, -1};
  datamunge_cvec_f64 br[2] = {datamunge_cvec_f64_of(bad, 2), datamunge_cvec_f64_of(t0, 2)};
  CHECK_STATUS(datamunge_stats_polychoric_correlation(br, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polychoric_correlation: counts must be finite and nonnegative");

  const int* cols[2] = {x, y};
  const size_t sizes[2] = {6, 6};
  double m[4];
  CHECK_OK(datamunge_stats_polychoric_matrix(cols, sizes, 2, datamunge_mat_f64_of(m, 2, 2)));
  CHECK(m[0] == 1 && m[3] == 1 && m[1] == m[2] && m[1] > 0);
  CHECK_STATUS(datamunge_stats_polychoric_matrix(cols, sizes, 1, datamunge_mat_f64_of(m, 1, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
