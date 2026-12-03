/** @file ransac_test.c
 *  @brief C tests for RANSAC line fitting (ransac.h). */
#include <datamunge/algorithms/ransac.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double *x, *y;
  char* label;
  CHECK_OK(datamunge_algorithms_ransac_example_points(80, 40, 7, 1000000, &x, &y, &label));
  CHECK(label[0] == 1 && label[79] == 1 && label[80] == 0);
  CHECK(x[0] >= 0 && x[0] < 10 && fabs(y[0] - (2 * x[0] + 1)) < 0.5);

  const datamunge_algorithms_RansacOptions o = {1000000, 1000000, 10000000, 1000000};
  datamunge_algorithms_RansacRun r;
  CHECK_OK(datamunge_algorithms_ransac_line(x, y, 120, 0.15, 200, 3, &o, true, &r));
  CHECK(r.found && r.refitted && r.draws == 400 && r.trial_count == 200 && r.winning_trial < 200);
  CHECK(fabs(r.line.a * r.line.a + r.line.b * r.line.b - 1) < 1e-12);
  CHECK_NEAR(-r.line.a / r.line.b, 2.0, 0.05);
  CHECK_NEAR(-r.line.c / r.line.b, 1.0, 0.2);
  size_t count = 0;
  for (size_t i = 0; i < 120; ++i) count += fabs(r.line.a * x[i] + r.line.b * y[i] + r.line.c) <= .15;
  CHECK(count == r.line.inlier_count && r.line.inlier_count >= 70 && r.line.inlier_count < 100);
  CHECK(r.trials[r.winning_trial].improved && r.trials[r.winning_trial].count == r.hypothesis.inlier_count);
  datamunge_algorithms_RansacRun_free(&r);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(label);

  /* Coincident points and too-few points find nothing. */
  const double cx[] = {1, 1}, cy[] = {2, 2};
  CHECK_OK(datamunge_algorithms_ransac_line(cx, cy, 2, .1, 20, 0, &o, false, &r));
  CHECK(!r.found && r.skipped_coincident + r.skipped_duplicates == 20 && r.line.trials == 20);
  CHECK(r.line.inliers == NULL && r.winning_trial == SIZE_MAX);
  datamunge_algorithms_RansacRun_free(&r);
  CHECK_OK(datamunge_algorithms_ransac_line(cx, cy, 1, .1, 20, 0, &o, false, &r));
  CHECK(!r.found && r.draws == 0 && r.line.trials == 0);
  CHECK_STATUS(datamunge_algorithms_ransac_line(cx, cy, 2, -.1, 1, 0, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RANSAC: shape/threshold");

  size_t n = 0;
  CHECK_OK(datamunge_algorithms_ransac_required_iterations(.67, 2, .99, &n));
  CHECK(n == 8);
  CHECK_OK(datamunge_algorithms_ransac_pair_iterations(2, 2, .99, &n));
  CHECK(n == 7);
  CHECK_OK(datamunge_algorithms_ransac_required_iterations(1, 3, .99, &n));
  CHECK(n == 1);
  CHECK_STATUS(datamunge_algorithms_ransac_required_iterations(0, 2, .99, &n), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STATUS(datamunge_algorithms_ransac_pair_iterations(3, 2, .99, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_ransac_example_points(5, 5, 1, 9, &x, &y, &label), DATAMUNGE_LENGTH_ERROR);
  CHECK(x == NULL);
  return check_finish();
}
