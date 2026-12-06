/** @file ordinal_regression_test.c
 *  @brief C tests of proportional-odds regression (datamunge/stats/ordinal_regression.h).
 */
#include <datamunge/stats/ordinal_regression.h>

#include "../check.h"

int main(void) {
  /* No predictors: the cutpoints are the empirical cumulative logits (2, 3, 5 of 10). */
  int64_t labels[10];
  for (int i = 0; i < 10; ++i) labels[i] = i < 2 ? 1 : (i < 5 ? 4 : 8);
  datamunge_stats_OrdinalRegressionResult r;
  CHECK_OK(datamunge_stats_ordinal_regression(datamunge_cmat_f64_of(NULL, 10, 0), labels, 10, NULL, &r));
  CHECK(r.level_count == 3 && r.levels[0] == 1 && r.levels[2] == 8 && r.p == 0);
  CHECK(r.status == DATAMUNGE_STATS_ORDINAL_REGRESSION_CONVERGED && !r.has_parallel_slopes);
  CHECK_NEAR(r.cutpoints[0], log(2.0 / 8.0), 1e-9);
  CHECK_NEAR(r.cutpoints[1], log(5.0 / 5.0), 1e-9);
  CHECK_NEAR(r.fitted_probabilities[0], 0.2, 1e-9);
  CHECK_NEAR(r.fitted_probabilities[1], 0.3, 1e-9);
  CHECK_NEAR(r.fitted_probabilities[2], 0.5, 1e-9);
  CHECK_NEAR(r.covariance[0], 1 / (10 * 0.2 * 0.8), 1e-7);
  datamunge_stats_OrdinalRegressionResult_clear(&r);

  /* One predictor: a positive slope, probabilities that sum to one and a score test. */
  double x[30];
  int64_t y[30];
  for (int i = 0; i < 30; ++i) {
    x[i] = i / 3.0;
    y[i] = (i + (i * 7) % 11) / 14;
  }
  CHECK_OK(datamunge_stats_ordinal_regression(datamunge_cmat_f64_of(x, 30, 1), y, 30, NULL, &r));
  CHECK(r.level_count == 3 && r.coefficients[0] > 0);
  CHECK(r.has_parallel_slopes && r.parallel_slopes.degrees_of_freedom == 1);
  CHECK(r.parallel_slopes.p_value >= 0 && r.parallel_slopes.p_value <= 1);
  int sums = 1;
  for (int i = 0; i < 30; ++i)
    if (fabs(r.fitted_probabilities[3 * i] + r.fitted_probabilities[3 * i + 1] + r.fitted_probabilities[3 * i + 2] - 1) >
        1e-12)
      sums = 0;
  CHECK(sums);
  double probs[3];
  const double q = 2.0;
  CHECK_OK(datamunge_stats_ordinal_regression_predict(r.cutpoints, 2, 3, r.coefficients, 1, datamunge_cmat_f64_of(&q, 1, 1),
                                                      probs));
  CHECK(probs[0] == r.fitted_probabilities[18] && probs[2] == r.fitted_probabilities[20]);
  const double cuts[2] = {1.25, 2.5}, coefficient = 2.5, at_cut = .5;
  CHECK_OK(datamunge_stats_ordinal_regression_predict(cuts, 2, 3, &coefficient, 1,
                                                      datamunge_cmat_f64_of(&at_cut, 1, 1), probs));
  CHECK_NEAR(probs[0], .5, 1e-15);
  const double backwards[2] = {1, 0};
  CHECK_STATUS(datamunge_stats_ordinal_regression_predict(backwards, 2, 3, r.coefficients, 1,
                                                          datamunge_cmat_f64_of(&q, 1, 1), probs),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ordinal_regression: invalid prediction design or fitted parameters");
  datamunge_stats_OrdinalRegressionResult_clear(&r);

  for (int i = 0; i < 10; ++i) labels[i] = 3;
  CHECK_STATUS(datamunge_stats_ordinal_regression(datamunge_cmat_f64_of(NULL, 10, 0), labels, 10, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ordinal_regression: at least two levels are required");
  for (int i = 0; i < 30; ++i) x[i] = 1;
  CHECK_STATUS(datamunge_stats_ordinal_regression(datamunge_cmat_f64_of(x, 30, 1), y, 30, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ordinal_regression: predictor must vary and have finite range");
  return check_finish();
}
