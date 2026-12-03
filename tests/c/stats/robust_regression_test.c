/** @file robust_regression_test.c
 *  @brief C tests for robust IRLS regression. */
#include <datamunge/stats/robust_regression.h>

#include "../check.h"

int main(void) {
  /* y = 1 + 2 x exactly, with one gross outlier. */
  double x[20], y[10];
  for (int i = 0; i < 10; ++i) {
    x[2 * i] = 1;
    x[2 * i + 1] = i;
    y[i] = 1 + 2 * i + (i % 3 == 0 ? 0.01 : -0.01);
  }
  y[9] = 100;
  datamunge_stats_RobustRegressionOptions o = datamunge_stats_RobustRegressionOptions_default();
  o.loss = DATAMUNGE_STATS_ROBUST_LOSS_TUKEY_BISQUARE;
  datamunge_stats_RobustRegressionResult r;
  CHECK_OK(datamunge_stats_robust_regression(datamunge_mat_f64_const(datamunge_mat_f64_of(x, 10, 2)),
                                             datamunge_cvec_f64_of(y, 10), &o, &r));
  CHECK(r.p == 2 && r.n == 10);
  CHECK_NEAR(r.coefficients[0], 1, 0.05);
  CHECK_NEAR(r.coefficients[1], 2, 0.01);
  CHECK(r.weights[9] == 0); /* bisquare rejects the outlier */
  CHECK(r.status == DATAMUNGE_STATS_ROBUST_CONVERGED && r.iterations > 0);
  datamunge_stats_RobustRegressionResult_clear(&r);
  CHECK(r.coefficients == NULL);

  /* Huber with default options keeps a positive weight on the outlier. */
  CHECK_OK(datamunge_stats_robust_regression(datamunge_cmat_f64_of(x, 10, 2), datamunge_cvec_f64_of(y, 10), NULL, &r));
  CHECK(r.weights[9] > 0 && r.weights[9] < 0.1 && r.weights[0] == 1);
  datamunge_stats_RobustRegressionResult_clear(&r);

  /* Exact fit: zero scale. */
  for (int i = 0; i < 10; ++i) y[i] = 1 + 2 * i;
  CHECK_OK(datamunge_stats_robust_regression(datamunge_cmat_f64_of(x, 10, 2), datamunge_cvec_f64_of(y, 10), NULL, &r));
  CHECK(r.status == DATAMUNGE_STATS_ROBUST_ZERO_SCALE && r.scale == 0 && r.iterations == 0);
  datamunge_stats_RobustRegressionResult_clear(&r);

  CHECK_STATUS(datamunge_stats_robust_regression(datamunge_cmat_f64_of(x, 2, 2), datamunge_cvec_f64_of(y, 2), NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "robust_regression: invalid design or response");
  o.max_iterations = 0;
  CHECK_STATUS(datamunge_stats_robust_regression(datamunge_cmat_f64_of(x, 10, 2), datamunge_cvec_f64_of(y, 10), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "robust_regression: invalid fitting controls");
  for (int i = 0; i < 10; ++i) x[2 * i + 1] = 0;
  CHECK_STATUS(datamunge_stats_robust_regression(datamunge_cmat_f64_of(x, 10, 2), datamunge_cvec_f64_of(y, 10), NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "robust_regression: design is rank deficient");
  return check_finish();
}
