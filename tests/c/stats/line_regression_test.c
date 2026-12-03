/* C tests for datamunge/stats/line_regression.h. */
#include <datamunge/stats/line_regression.h>

#include "../check.h"

int main(void) {
  /* Exact line y = 2 + 3x with one gross outlier: both median lines recover it. */
  const double x[] = {0, 1, 2, 3, 4, 5, 6};
  const double y[] = {2, 5, 8, 11, 100, 17, 20};
  datamunge_stats_LineCoefficients c;
  CHECK_OK(datamunge_stats_theil_sen_regression(x, y, 7, &c));
  CHECK(c.slope == 3.0 && c.intercept == 2.0);
  CHECK_OK(datamunge_stats_repeated_median_regression(x, y, 7, &c));
  CHECK(c.slope == 3.0 && c.intercept == 2.0);
  /* Even number of slopes: midpoint median. x = 0,1,2; y = 0,1,3: slopes 1, 3, 1.5 -> 1.5. */
  const double x3[] = {0, 1, 2}, y3[] = {0, 1, 3};
  CHECK_OK(datamunge_stats_theil_sen_regression(x3, y3, 3, &c));
  CHECK(c.slope == 1.5);
  const double xc[] = {1, 1, 1};
  CHECK_STATUS(datamunge_stats_theil_sen_regression(xc, y3, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "theil_sen_regression: predictor must vary");
  CHECK_STATUS(datamunge_stats_repeated_median_regression(xc, y3, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "repeated_median_regression: predictor must vary");
  CHECK_STATUS(datamunge_stats_theil_sen_regression(x, y, 1, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "line regression: need at least two finite paired measurements");

  /* Deming with ratio 1 on an exact line is the line itself. */
  const double xd[] = {0, 1, 2, 3}, yd[] = {1, 3, 5, 7};
  datamunge_stats_DemingLine d;
  CHECK_OK(datamunge_stats_deming_regression(xd, yd, 4, 1.0, &d));
  CHECK_NEAR(d.center_x, 1.5, 1e-15);
  CHECK_NEAR(d.center_y, 4.0, 1e-15);
  CHECK(d.has_coefficients);
  CHECK_NEAR(d.coefficients.slope, 2.0, 1e-15);
  CHECK_NEAR(d.coefficients.intercept, 1.0, 1e-15);
  CHECK_NEAR(d.direction_x * d.direction_x + d.direction_y * d.direction_y, 1.0, 1e-15);
  /* A vertical line has no coefficients. */
  const double xv[] = {2, 2, 2}, yv[] = {0, 1, 5};
  CHECK_OK(datamunge_stats_deming_regression(xv, yv, 3, 1.0, &d));
  CHECK(!d.has_coefficients && d.direction_x == 0.0 && d.direction_y == 1.0);
  CHECK_STATUS(datamunge_stats_deming_regression(xv, xv, 3, 1.0, &d), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "deming_regression: identical measurements have no principal direction");
  const double xs[] = {0, 1, 0, 1}, ys[] = {0, 0, 1, 1};
  CHECK_STATUS(datamunge_stats_deming_regression(xs, ys, 4, 1.0, &d), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "deming_regression: scaled principal directions are tied");
  CHECK_STATUS(datamunge_stats_deming_regression(xd, yd, 4, 0.0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "deming_regression: error variance ratio must be positive and finite");
  return check_finish();
}
