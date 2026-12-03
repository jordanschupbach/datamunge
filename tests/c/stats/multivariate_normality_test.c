/** @file multivariate_normality_test.c
 *  @brief C tests for the Mardia and Henze-Zirkler tests. */
#include <datamunge/stats/multivariate_normality.h>

#include "../check.h"

int main(void) {
  const double x[] = {-2, -1, 1, 2};
  datamunge_stats_MardiaTestResult m;
  CHECK_OK(datamunge_stats_mardia_test(datamunge_cmat_f64_of(x, 4, 1), &m));
  CHECK_NEAR(m.skewness, 0, 1e-12);
  CHECK_NEAR(m.skewness_df, 1, 0);
  CHECK_NEAR(m.kurtosis, 1.36, 1e-12); /* mean of z^4 with z^2 = {1.6, .4, .4, 1.6} */
  CHECK(m.skewness_p_value > 0.99 && m.kurtosis_p_value > 0 && m.kurtosis_p_value <= 1);

  datamunge_stats_HenzeZirklerTestResult h;
  CHECK_OK(datamunge_stats_henze_zirkler_test(datamunge_cmat_f64_of(x, 4, 1), &h));
  CHECK(h.statistic >= 0 && h.bandwidth > 0 && h.p_value > 0 && h.p_value <= 1);

  /* two columns, 6 rows */
  const double y[] = {1, 2, 2, 1, 3, 5, 4, 3, 5, 6, 7, 4};
  CHECK_OK(datamunge_stats_mardia_test(datamunge_cmat_f64_of(y, 6, 2), &m));
  CHECK_NEAR(m.skewness_df, 4, 0);
  CHECK(m.skewness >= 0);

  CHECK_STATUS(datamunge_stats_mardia_test(datamunge_cmat_f64_of(x, 2, 1), &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "multivariate normality: require finite data and at least two more rows than columns");
  const double c[] = {3, 3, 3, 3};
  CHECK_STATUS(datamunge_stats_henze_zirkler_test(datamunge_cmat_f64_of(c, 4, 1), &h), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "multivariate normality: constant feature");
  const double s[] = {1, 2, 2, 4, 3, 6, 4, 8, 5, 10};
  CHECK_STATUS(datamunge_stats_mardia_test(datamunge_cmat_f64_of(s, 5, 2), &m), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "multivariate normality: singular covariance");
  const double nan[] = {1, 2, NAN, 4};
  CHECK_STATUS(datamunge_stats_mardia_test(datamunge_cmat_f64_of(nan, 4, 1), &m), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
