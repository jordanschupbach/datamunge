/* C tests for stats/mean_shift_plots.h. */
#include <datamunge/stats/mean_shift_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double data[8] = {0, 0, 0.1, 0.2, 3, 3, 3.1, 2.9}, one[2] = {5, 5};
  const double start[2] = {0.05, 0.1}, far[2] = {50, 50};
  double* path = NULL;
  size_t n = 0;
  datamunge_stats_MeanShiftPlotOptions o = datamunge_stats_MeanShiftPlotOptions_default();
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  /* One observation: a single update reaches it exactly, the next does not move. */
  CHECK_OK(datamunge_stats_mean_shift_path(datamunge_cmat_f64_of(one, 1, 2), far, 2, 1.0, 300, 1e-8, &path, &n));
  CHECK(n == 3 && path[0] == 50 && path[2] == 5 && path[3] == 5 && path[4] == 5);
  datamunge_free(path);
  CHECK_OK(datamunge_stats_mean_shift_path(datamunge_cmat_f64_of(data, 4, 2), start, 2, 0.5, 0, 1e-8, &path, &n));
  CHECK(n == 1 && path[0] == 0.05);
  datamunge_free(path);
  CHECK_OK(datamunge_stats_mean_shift_path(datamunge_cmat_f64_of(data, 4, 2), start, 2, 0.5, 300, 1e-8, &path, &n));
  CHECK(n >= 2 && fabs(path[2 * (n - 1)] - 0.05) < 1e-6 && fabs(path[2 * (n - 1) + 1] - 0.1) < 1e-6);
  datamunge_free(path);
  CHECK_STATUS(datamunge_stats_mean_shift_path(datamunge_cmat_f64_of(data, 4, 2), start, 2, 0, 300, 1e-8, &path, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mean_shift_path: bandwidth must be positive");
  CHECK_STATUS(datamunge_stats_mean_shift_path(datamunge_cmat_f64_of(data, 4, 2), start, 1, 1, 300, 1e-8, &path, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mean_shift_path: start must have one value per column");
  CHECK(path == NULL && n == 0);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  o.resolution = 5;
  CHECK_OK(datamunge_stats_plot_mean_shift(&b, datamunge_cmat_f64_of(data, 4, 2), 0.5, &o));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Mean shift"));
  CHECK(text_is(v.subtitle, "bandwidth 0.5: 2 modes holding 2, 2 observations; paths take up to 7 steps"));
  CHECK(v.n_series >= 3 && text_is(v.series[v.n_series - 1].label, "modes") && v.series[v.n_series - 1].nx == 2);
  CHECK(v.n_series >= 3 && text_is(v.series[v.n_series - 3].label, "mode 1 basin (2)"));
  CHECK(v.settings->x_min == -0.5 && v.settings->x_max == 3.6);
  CHECK_STATUS(datamunge_stats_plot_mean_shift(&b, datamunge_cmat_f64_of(data, 2, 4), 0.5, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_mean_shift: data must have two columns");
  CHECK_STATUS(datamunge_stats_plot_mean_shift(&b, datamunge_cmat_f64_of(data, 4, 2), -1, &o), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
