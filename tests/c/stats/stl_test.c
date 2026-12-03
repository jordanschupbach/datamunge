/* C tests for datamunge/stats/stl.h. */
#include <datamunge/stats/stl.h>

#include "../check.h"

int main(void) {
  /* Pure seasonal pattern plus a linear trend, period 4, 10 cycles. */
  enum { N = 40 };
  const double pattern[4] = {1.0, -0.5, 0.25, -0.75};
  double y[N], s[N], t[N], r[N], w[N];
  for (int i = 0; i < N; ++i) y[i] = pattern[i % 4] + 0.1 * i;
  datamunge_stats_StlOptions o = datamunge_stats_stl_options_default();
  o.period = 4;
  datamunge_stats_StlWindows win;
  CHECK_OK(datamunge_stats_stl_decomposition(y, N, &o, s, t, r, w, &win));
  CHECK(win.seasonal_window == 10 * N + 1);
  CHECK(win.lowpass_window == 5);
  for (int i = 0; i < N; ++i) {
    CHECK_NEAR(s[i] + t[i] + r[i], y[i], 1e-12);
    CHECK(w[i] == 1.0);
  }
  /* Periodic seasonal component is exactly periodic. */
  for (int i = 4; i < N; ++i) CHECK(s[i] == s[i - 4]);
  CHECK_NEAR(s[0] - s[1], 1.5, 0.05);
  /* Robust fit downweights an outlier. */
  y[17] += 50;
  o.robust = 1;
  o.has_seasonal_window = 1;
  o.seasonal_window = 7;
  CHECK_OK(datamunge_stats_stl_decomposition(y, N, &o, s, t, r, w, &win));
  {
    double wmin = 1.0;
    for (int i = 0; i < N; ++i) {
      CHECK(w[i] >= 0.0 && w[i] <= 1.0);
      CHECK_NEAR(s[i] + t[i] + r[i], y[i], 1e-9);
      if (w[i] < wmin) wmin = w[i];
    }
    CHECK(wmin == 0.0); /* the outlier's neighbourhood gets zero weight */
  }
  /* Errors. */
  CHECK_STATUS(datamunge_stats_stl_decomposition(y, 8, &o, s, t, r, w, &win), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stl_decomposition: need period >= 2 and more than two periods");
  o.trend_degree = 2;
  CHECK_STATUS(datamunge_stats_stl_decomposition(y, N, &o, s, t, r, w, &win), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stl_decomposition: degrees must be 0 or 1");
  o.trend_degree = 1;
  o.has_inner = 1;
  o.inner = 0;
  CHECK_STATUS(datamunge_stats_stl_decomposition(y, N, &o, s, t, r, w, &win), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stl_decomposition: strides and inner passes must be positive");
  y[3] = NAN;
  CHECK_STATUS(datamunge_stats_stl_decomposition(y, N, &o, s, t, r, w, &win), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stl_decomposition: series must be finite");
  return check_finish();
}
