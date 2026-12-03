/** @file monotone_cubic_test.c
 *  @brief C tests for monotone cubic Hermite interpolation. */
#include <datamunge/algorithms/monotone_cubic.h>

#include "../check.h"

int main(void) {
  const double xs[4] = {0, 1, 2, 3}, ys[4] = {0, 1, 1, 2};
  double tangents[4];
  datamunge_algorithms_MonotoneCubicDecision d[3];
  CHECK_OK(datamunge_algorithms_monotone_cubic_prepare(xs, 4, ys, 4, 0, tangents, d));
  CHECK(d[1].flat && tangents[1] == 0 && tangents[2] == 0);
  CHECK(tangents[0] == 1 && tangents[3] == 1);
  double v;
  CHECK_OK(datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, 4, 1.5, &v));
  CHECK(v == 1.0);
  CHECK_OK(datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, 4, -5, &v));
  CHECK(v == 0.0);
  CHECK_OK(datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, 4, 9, &v));
  CHECK(v == 2.0);
  CHECK_OK(datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, 4, 2, &v));
  CHECK(v == 1.0);
  /* monotone between nodes */
  double prev = -1;
  int monotone = 1;
  for (int i = 0; i <= 300; ++i) {
    CHECK_OK(datamunge_algorithms_monotone_cubic_interpolate(xs, 4, ys, 4, i / 100.0, &v));
    if (v < prev) monotone = 0;
    prev = v;
  }
  CHECK(monotone);
  /* linear data reproduced */
  const double ly[4] = {1, 3, 5, 7};
  CHECK_OK(datamunge_algorithms_monotone_cubic_interpolate(xs, 4, ly, 4, 0.25, &v));
  CHECK_NEAR(v, 1.5, 1e-15);
  /* scaling: steep jump */
  const double sy[4] = {0, 0, 10, 10};
  CHECK_OK(datamunge_algorithms_monotone_cubic_prepare(xs, 4, sy, 4, 0, tangents, d));
  CHECK(d[0].flat && d[2].flat);

  CHECK_STATUS(datamunge_algorithms_monotone_cubic_prepare(xs, 1, ys, 1, 0, tangents, d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MonotoneCubic: need equal arrays with at least two nodes");
  const double bad[3] = {0, 2, 1};
  CHECK_STATUS(datamunge_algorithms_monotone_cubic_prepare(bad, 3, ys, 3, 0, tangents, d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MonotoneCubic: finite, strictly ordered nodes required");
  CHECK_STATUS(datamunge_algorithms_monotone_cubic_prepare(xs, 4, ys, 4, 3, tangents, d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, 4, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MonotoneCubic::evaluate: finite query required");
  const double hy[2] = {-1e308, 1e308};
  CHECK_STATUS(datamunge_algorithms_monotone_cubic_prepare(xs, 2, hy, 2, 0, tangents, d), DATAMUNGE_OVERFLOW);
  return check_finish();
}
