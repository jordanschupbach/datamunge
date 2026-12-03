/* C tests for causal/rd_plots.h. */
#include <datamunge/causal/rd_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  enum { N = 200 };
  double x[N], y[N];
  const double scales[2] = {0.5, 1.0}, bad_scales[1] = {0};
  datamunge_causal_RdOptions o = datamunge_causal_RdOptions_default();
  datamunge_plot_RPlot *rm = NULL, *rs = NULL;
  datamunge_plot_PlotBuilder mb, sb;
  datamunge_plot_PlotView vm, vs;
  int i;
  /* Exactly linear on each side with a jump of 1: the local linear fits are exact. */
  for (i = 0; i < N; ++i) {
    x[i] = -1 + 2.0 * (i + 0.5) / N;
    y[i] = 0.5 * x[i] + (x[i] >= 0 ? 1 : 0);
  }
  o.bandwidth = 0.5;
  CHECK_OK(datamunge_plot_RPlot_create(&rm));
  CHECK_OK(datamunge_plot_RPlot_create(&rs));
  mb = datamunge_plot_RPlot_builder(rm);
  sb = datamunge_plot_RPlot_builder(rs);
  CHECK_OK(datamunge_causal_plot_rd(&mb, &sb, y, N, x, N, &o, 10, scales, 2));
  datamunge_plot_RPlot_view(rm, &vm);
  datamunge_plot_RPlot_view(rs, &vs);
  CHECK(text_is(vm.title, "Regression discontinuity"));
  CHECK(strncmp(vm.subtitle.data, "jump 1; robust 95% CI [", 23) == 0);
  /* binned means, two fits, the jump */
  CHECK(vm.n_series == 4 && vm.series[0].nx == 20 && text_is(vm.series[0].label, "binned means"));
  CHECK(text_is(vm.series[1].label, "local polynomial fit") && vm.series[1].nx == 60);
  CHECK_NEAR(vm.series[1].x[0], -0.5, 1e-12);
  CHECK_NEAR(vm.series[2].y[59], 0.5 * 0.5 + 1, 1e-9);
  CHECK_NEAR(vm.series[3].y[1] - vm.series[3].y[0], 1, 1e-9);
  CHECK(text_is(vs.title, "Estimate against bandwidth") && vs.n_series == 2 && vs.series[0].nx == 4);
  CHECK(vs.series[1].x[0] == 0.25 && vs.series[1].x[1] == 0.5);
  datamunge_plot_RPlot_free(rs);
  CHECK_STATUS(datamunge_causal_plot_rd(&mb, NULL, y, N, x, N, &o, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rd: need at least one bin per side");
  CHECK_STATUS(datamunge_causal_plot_rd(&mb, NULL, y, N, x, N, &o, 5, bad_scales, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rd: bandwidth scales must be positive");
  CHECK_STATUS(datamunge_causal_plot_rd(&mb, NULL, y, N - 1, x, N, &o, 5, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rm);

  {
    double centers[4] = {-0.75, -0.25, 0.25, 0.75}, heights[4] = {0.4, 0.6, 0.3, 0.5};
    datamunge_causal_RdDensityTest t;
    memset(&t, 0, sizeof t);
    t.log_difference = -0.5, t.standard_error = 0.25, t.z = -2, t.p_value = 0.0456, t.density_left = 0.7,
    t.density_right = 0.2, t.bin_width = 0.5, t.bandwidth = 1, t.bin_centers = centers, t.bin_heights = heights,
    t.bin_count = 4;
    CHECK_OK(datamunge_plot_RPlot_create(&rm));
    mb = datamunge_plot_RPlot_builder(rm);
    CHECK_OK(datamunge_causal_plot_rd_density(&mb, &t, 4, 0));
    datamunge_plot_RPlot_view(rm, &vm);
    CHECK(text_is(vm.subtitle, "log jump -0.500 (SE 0.250), z = -2.00, p = 0.046; h = 1"));
    /* four bars, two side fits, the jump */
    CHECK(vm.n_series == 7 && vm.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
    /* two points per side: the fit passes through them, extrapolated to the cutoff */
    CHECK_NEAR(vm.series[4].y[39], 0.6 + 0.25 * 0.4, 1e-12);
    CHECK_NEAR(vm.settings->y_max, 0.6 * 1.2, 1e-15);
    CHECK_STATUS(datamunge_causal_plot_rd_density(&mb, &t, 3, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_rd_density: the test has no bins");
    datamunge_plot_RPlot_free(rm);
  }
  return check_finish();
}
