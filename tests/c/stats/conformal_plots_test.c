/* C tests for datamunge/stats/conformal_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/conformal_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static void test_intervals(void) {
  /* x descending so the band must be sorted; point 3 lies outside its interval. */
  const double x[4] = {3, 2, 1, 0}, truth[4] = {3, 2, 5, 0}, lo[4] = {2, 1, 0, -1}, hi[4] = {4, 3, 2, 1};
  datamunge_stats_ConformalIntervalPlotOptions o = {0.1, 2, 600, {"x", 1}, {"y", 1}, {"Bands", 5}};
  datamunge_plot_RPlot *a = NULL, *b = NULL;
  datamunge_plot_PlotBuilder ba, bb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&a));
  CHECK_OK(datamunge_plot_RPlot_create(&b));
  ba = datamunge_plot_RPlot_builder(a);
  bb = datamunge_plot_RPlot_builder(b);
  CHECK_OK(datamunge_stats_plot_conformal_intervals(&ba, &bb, x, 4, truth, 4, lo, 4, hi, 4, &o));
  datamunge_plot_RPlot_view(a, &v);
  CHECK(text_is(v.title, "Bands"));
  CHECK(v.n_series == 3 && v.series[0].nx == 8 && v.series[0].x[0] == 0 && v.series[0].x[7] == 0);
  CHECK(v.series[0].y[0] == -1 && v.series[0].y[4] == 4);
  CHECK(text_is(v.series[2].label, "outside") && v.series[2].nx == 1 && v.series[2].x[0] == 1);
  CHECK(text_is(v.subtitle, "coverage 75.0% (target 90%); mean width 2"));
  datamunge_plot_RPlot_view(b, &v);
  CHECK(text_is(v.title, "Coverage by bin"));
  CHECK(v.n_ablines == 1 && fabs(v.ablines[0].value - 0.9) < 1e-15);
  CHECK(v.subtitle.size > 8 && memcmp(v.subtitle.data, "2 bins: 50.0% to 100.0%", 23) == 0);
  CHECK_STATUS(datamunge_stats_plot_conformal_intervals(&ba, &bb, x, 4, truth, 3, lo, 4, hi, 4, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_conformal_intervals: inputs must be non-empty and of equal length");
  o.bins = 0;
  CHECK_STATUS(datamunge_stats_plot_conformal_intervals(&ba, &bb, x, 4, truth, 4, lo, 4, hi, 4, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_conformal_intervals: need at least one bin");
  datamunge_plot_RPlot_free(a);
  datamunge_plot_RPlot_free(b);
}

static void test_sets(void) {
  const double cov[2] = {0.95, 0.85};
  const size_t counts[3] = {1, 8, 1};
  datamunge_stats_ConformalEvaluationView e = {0.9, 1.0, 0.1, cov, 2, counts, 3};
  const datamunge_text methods[1] = {{"LAC", 3}}, classes[2] = {{"a", 1}, {"b", 1}};
  datamunge_plot_RPlot *a = NULL, *b = NULL;
  datamunge_plot_PlotBuilder ba, bb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&a));
  CHECK_OK(datamunge_plot_RPlot_create(&b));
  ba = datamunge_plot_RPlot_builder(a);
  bb = datamunge_plot_RPlot_builder(b);
  CHECK_OK(datamunge_stats_plot_conformal_sets(&ba, &bb, &e, 1, methods, 1, classes, 2, 0.1));
  datamunge_plot_RPlot_view(a, &v);
  CHECK(v.n_series == 4 && text_is(v.series[3].label, "LAC (mean size 1.00)"));
  CHECK(text_is(v.subtitle, "empty sets: LAC 10.0%"));
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], "2"));
  datamunge_plot_RPlot_view(b, &v);
  CHECK(text_is(v.subtitle, "class coverage from 85.0% to 95.0%; target 90%"));
  CHECK(fabs(v.settings->y_min - 0.7) < 1e-12);
  e.n_size_counts = 4;
  CHECK_STATUS(datamunge_stats_plot_conformal_sets(&ba, &bb, &e, 1, methods, 1, classes, 2, 0.1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_conformal_sets: evaluation does not match the classes");
  datamunge_plot_RPlot_free(a);
  datamunge_plot_RPlot_free(b);
}

int main(void) {
  test_intervals();
  test_sets();
  return check_finish();
}
