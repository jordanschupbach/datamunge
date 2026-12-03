/* C tests for datamunge/stats/lowess.h. */
#include <datamunge/stats/lowess.h>

#include "../check.h"

int main(void) {
  /* A straight line is reproduced exactly (local linear fits), in sorted order. */
  double x[20], y[20], xs[20], ys[20];
  for (int i = 0; i < 20; ++i) {
    x[i] = (double)((i * 7) % 20);
    y[i] = 1.0 + 0.5 * x[i];
  }
  CHECK_OK(datamunge_stats_lowess(x, y, 20, 2.0 / 3.0, 3, -1.0, xs, ys));
  for (int i = 0; i < 20; ++i) {
    CHECK(xs[i] == (double)i);
    CHECK_NEAR(ys[i], 1.0 + 0.5 * i, 1e-12);
  }
  /* A single gross outlier is downweighted by the robustness iterations. */
  y[3] += 100.0;
  CHECK_OK(datamunge_stats_lowess(x, y, 20, 2.0 / 3.0, 3, -1.0, xs, ys));
  CHECK_NEAR(ys[10], 6.0, 1e-3);
  CHECK(ys[(int)x[3]] < y[3]);
  /* One point is returned as is; zero points is a no-op. */
  CHECK_OK(datamunge_stats_lowess(x, y, 1, 0.5, 3, -1.0, xs, ys));
  CHECK(xs[0] == x[0] && ys[0] == y[0]);
  CHECK_OK(datamunge_stats_lowess(x, y, 0, 0.5, 3, -1.0, xs, ys));
  CHECK_STATUS(datamunge_stats_lowess(x, y, 20, 0.0, 3, -1.0, xs, ys), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lowess: f must be positive");
  return check_finish();
}
