/** @file missing_data_test.c
 *  @brief C tests for missing-data patterns, MVN EM and Little's test (missing_data.h). */
#include <datamunge/stats/missing_data.h>

#include "../check.h"

#include <math.h>

int main(void) {
  const double N = NAN;
  const double x[12] = {1, 2, N, 4, 3, 5, 5, N, 7, 8, N, N};
  datamunge_stats_MissingPatterns pats;
  CHECK_OK(datamunge_stats_missing_patterns(datamunge_cmat_f64_of(x, 6, 2), &pats));
  CHECK(pats.count == 4);
  /* Rows 0, 2, 4 are complete; row 1 misses x0; row 3 misses x1; row 5 misses both. */
  CHECK(pats.observed[0] == 1 && pats.observed[1] == 1);
  CHECK(pats.starts[1] - pats.starts[0] == 3 && pats.rows[0] == 0 && pats.rows[1] == 2 && pats.rows[2] == 4);
  CHECK(pats.observed[2] == 0 && pats.observed[3] == 1 && pats.rows[3] == 1);
  CHECK(pats.observed[6] == 0 && pats.observed[7] == 0 && pats.rows[5] == 5);
  datamunge_stats_MissingPatterns_clear(&pats);

  /* Complete data: EM gives the ML mean and covariance in one step. */
  const double c[8] = {1, 2, 2, 1, 3, 5, 6, 4};
  const datamunge_stats_MvnEmOptions o = {10000, 1e-10};
  datamunge_stats_MvnEmResult r;
  double mean[2], cov[4];
  CHECK_OK(datamunge_stats_em_multivariate_normal(datamunge_cmat_f64_of(c, 4, 2), &o, &r, mean, cov));
  CHECK(r.converged && r.cases == 4 && r.patterns == 1);
  CHECK_NEAR(mean[0], 3, 1e-14);
  CHECK_NEAR(mean[1], 3, 1e-14);
  CHECK_NEAR(cov[0], (4 + 1 + 0 + 9) / 4.0, 1e-13);
  CHECK_NEAR(cov[1], (-2 * -1 + -1 * -2 + 0 + 3 * 1) / 4.0, 1e-13);

  datamunge_stats_MvnRegression reg;
  double slope[1];
  const size_t pred[1] = {0};
  CHECK_OK(datamunge_stats_mvn_regression(mean, 2, datamunge_cmat_f64_of(cov, 2, 2), 1, pred, 1, &reg, slope));
  CHECK_NEAR(slope[0], cov[1] / cov[0], 1e-14);
  CHECK_NEAR(reg.intercept, mean[1] - slope[0] * mean[0], 1e-14);

  /* Errors. */
  datamunge_stats_LittleMcarTest lt;
  CHECK_STATUS(datamunge_stats_little_mcar_test(datamunge_cmat_f64_of(c, 4, 2), &o, &lt, mean, cov), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "little_mcar_test: need at least two missing-data patterns");
  CHECK_OK(datamunge_stats_little_mcar_test(datamunge_cmat_f64_of(x, 6, 2), &o, &lt, mean, cov));
  CHECK(lt.patterns == 3 && lt.df == 2 && lt.p_value >= 0 && lt.p_value <= 1);
  const double inf[2] = {INFINITY, 1};
  CHECK_STATUS(datamunge_stats_missing_patterns(datamunge_cmat_f64_of(inf, 1, 2), &pats), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "missing_patterns: values must be finite or NaN");
  CHECK_STATUS(datamunge_stats_mvn_regression(mean, 2, datamunge_cmat_f64_of(cov, 2, 2), 0, pred, 1, &reg, slope),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
