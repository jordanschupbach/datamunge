/** @file online_statistics_test.c
 *  @brief The C running moments: Welford updates, widening, merges, covariance, traces and the offset study. */
#include <datamunge/algorithms/online_statistics.h>

#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_OnlineVariance v = {0, 0, 0}, w = {0, 0, 0};
  const double xs[8] = {2, 4, 4, 4, 5, 5, 7, 9};
  datamunge_algorithms_OnlineVarianceUpdate u;
  for (int i = 0; i < 8; ++i) CHECK_OK(datamunge_algorithms_OnlineVariance_add(i < 4 ? &v : &w, xs[i], &u));
  CHECK(u.after.count == 4 && !u.widened && u.input == 9);
  datamunge_algorithms_OnlineVarianceMerge m;
  CHECK_OK(datamunge_algorithms_OnlineVariance_merge(&v, &w, &m));
  CHECK(v.count == 8 && v.mean == 5 && v.m2 == 32 && datamunge_algorithms_OnlineVariance_variance(&v) == 4);
  CHECK(fabs(datamunge_algorithms_OnlineVariance_sample_stddev(&v) - sqrt(32.0 / 7)) < 1e-15);
  CHECK(m.left.count == 4 && m.right.count == 4 && m.delta == 3);

  datamunge_algorithms_OnlineVariance big = {0, 0, 0};
  CHECK_OK(datamunge_algorithms_OnlineVariance_add(&big, 1.7e308, NULL));
  /* The double delta overflows; the long double route still cannot represent M2 as a double. */
  CHECK_STATUS(datamunge_algorithms_OnlineVariance_add(&big, -1.7e308, &u), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "online moments: finite-double state/diagnostic required");
  CHECK(big.count == 1 && big.mean == 1.7e308);
  CHECK_STATUS(datamunge_algorithms_OnlineVariance_add(&big, NAN, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "online variance: finite observation required");

  datamunge_algorithms_OnlineCovariance c = {0, 0, 0, 0, {0, 0, 0}, {0, 0, 0}};
  for (int i = 0; i < 8; ++i) CHECK_OK(datamunge_algorithms_OnlineCovariance_add(&c, xs[i], 2 * xs[i] + 1));
  CHECK(c.count == 8 && c.mean_y == 11 && datamunge_algorithms_OnlineCovariance_covariance(&c) == 8);
  CHECK(fabs(datamunge_algorithms_OnlineCovariance_correlation(&c) - 1) < 1e-15);
  CHECK(datamunge_algorithms_OnlineCovariance_sample_covariance(&c) == 64.0 / 7);
  CHECK_STATUS(datamunge_algorithms_OnlineCovariance_add(&c, 1, INFINITY), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(c.count == 8);

  datamunge_algorithms_OnlineVarianceTrace t;
  CHECK_OK(datamunge_algorithms_online_variance_trace(xs, 8, 1000000, &t));
  CHECK(t.updates_size == 8 && t.captured_records == 10 && t.final_state.m2 == 32 && t.initial.count == 0);
  datamunge_algorithms_OnlineVarianceTrace_free(&t);
  datamunge_algorithms_OnlineVarianceTrace_free(NULL);
  CHECK_STATUS(datamunge_algorithms_online_variance_trace(xs, 8, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "online variance trace: complete record quota");

  static double base[10000], x[5000], y[5000];
  CHECK_OK(datamunge_algorithms_online_variance_demo_data(base, x, y));
  datamunge_algorithms_OnlineVariance d = {0, 0, 0};
  for (int i = 0; i < 10000; ++i) CHECK_OK(datamunge_algorithms_OnlineVariance_add(&d, base[i], NULL));
  CHECK(fabs(d.mean) < 0.05 && fabs(datamunge_algorithms_OnlineVariance_sample_variance(&d) - 1) < 0.05);
  const int ex[3] = {0, 8, 16};
  datamunge_algorithms_VarianceOffsetRow rows[3];
  CHECK_OK(datamunge_algorithms_online_variance_offset_study(base, 10000, ex, 3, 1000000, rows));
  CHECK(rows[0].offset == 1 && rows[0].distinct_values == 10000 && rows[0].welford_relative_error < 1e-12);
  CHECK(rows[2].naive_relative_error > rows[2].welford_relative_error && rows[2].distinct_values < 10000);
  CHECK_STATUS(datamunge_algorithms_online_variance_offset_study(base, 1, ex, 3, 0, rows), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_online_variance_offset_study(base, 10000, ex, 3, 100, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "online variance study: complete work geometry");
  return check_finish();
}
