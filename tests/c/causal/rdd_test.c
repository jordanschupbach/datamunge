/** @file rdd_test.c
 *  @brief C tests for regression discontinuity estimates, bandwidths and the density test. */
#include <datamunge/causal/rdd.h>
#include <math.h>
#include "../check.h"

enum { N = 400 };

static double unif(unsigned* s) {
  *s = *s * 1103515245u + 12345u;
  return (double)((*s >> 8) % 100000) / 100000.0;
}

int main(void) {
  static double x[N], y[N], t[N];
  unsigned s = 7u;
  for (int i = 0; i < N; ++i) {
    x[i] = 2 * unif(&s) - 1;
    const double e = unif(&s) + unif(&s) + unif(&s) - 1.5;
    t[i] = unif(&s) < (x[i] >= 0 ? 0.9 : 0.1) ? 1 : 0;
    y[i] = 1 + 0.5 * x[i] + 2.0 * (x[i] >= 0) + 0.2 * e;
  }
  datamunge_causal_RdOptions o = datamunge_causal_RdOptions_default();
  CHECK(o.order == 1 && o.bias_order == -1 && o.matches == 3 && isnan(o.bandwidth) && o.mass_point_adjust);

  datamunge_causal_RdBandwidths bw;
  CHECK_OK(datamunge_causal_rd_bandwidths(y, N, x, N, NULL, 0, NULL, &bw));
  CHECK(bw.h > 0 && bw.h <= 1 && bw.b > 0 && bw.pilot > 0);
  CHECK(!bw.mass_points && bw.distinct_left + bw.distinct_right <= N);

  datamunge_causal_RdResult r;
  CHECK_OK(datamunge_causal_regression_discontinuity(y, N, x, N, NULL, 0, NULL, &r));
  CHECK(!r.fuzzy);
  CHECK(fabs(r.conventional.estimate - 2.0) < 0.2);
  CHECK(r.conventional.p_value < 1e-6);
  CHECK(r.robust.standard_error > 0 && r.robust.lower < 2.0 && 2.0 < r.robust.upper);
  CHECK(r.n_left + r.n_right == N && r.effective_left <= r.n_left);
  CHECK(r.h_left == bw.h && r.b_left == bw.b);
  CHECK_NEAR(r.right_limit - r.left_limit, r.conventional.estimate, 1e-12);

  o.bandwidth = 0.5;
  o.variance = DATAMUNGE_CAUSAL_RD_HC2;
  o.kernel = DATAMUNGE_CAUSAL_RD_EPANECHNIKOV;
  CHECK_OK(datamunge_causal_regression_discontinuity(y, N, x, N, t, N, &o, &r));
  CHECK(r.fuzzy && r.h_left == 0.5 && r.b_left == 0.5);
  CHECK(fabs(r.first_stage_conventional.estimate - 0.8) < 0.25);
  CHECK(r.conventional.estimate > 1.5);

  o.bandwidth = -1;
  CHECK_STATUS(datamunge_causal_regression_discontinuity(y, N, x, N, NULL, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "regression_discontinuity: bandwidths must be positive");
  o = datamunge_causal_RdOptions_default();
  o.derivative = 2;
  CHECK_STATUS(datamunge_causal_regression_discontinuity(y, N, x, N, NULL, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "regression_discontinuity: need 0 <= derivative <= order < bias_order");
  CHECK_STATUS(datamunge_causal_regression_discontinuity(y, N - 1, x, N, NULL, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "regression_discontinuity: input sizes differ");
  CHECK_STATUS(datamunge_causal_regression_discontinuity(y, 3, x, 3, NULL, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_causal_RdDensityTest d;
  CHECK_OK(datamunge_causal_rd_density_test(x, N, 0.0, NAN, NAN, &d));
  CHECK(d.bin_count > 4 && d.bin_width > 0 && d.bandwidth > 0);
  CHECK(d.p_value > 0.001);
  double mass = 0;
  for (size_t k = 0; k < d.bin_count; ++k) mass += d.bin_heights[k] * d.bin_width;
  CHECK_NEAR(mass, 1.0, 1e-12);
  datamunge_causal_RdDensityTest_free(&d);
  CHECK(d.bin_centers == NULL);
  datamunge_causal_RdDensityTest_free(NULL);
  CHECK_STATUS(datamunge_causal_rd_density_test(x, N, 0.0, 0.0, NAN, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rd_density_test: widths must be positive");
  CHECK_STATUS(datamunge_causal_rd_density_test(x, 15, 0.0, NAN, NAN, &d), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
