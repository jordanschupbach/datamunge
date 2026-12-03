/* C tests for datamunge/stats/tolerance_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/tolerance_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double x[60];
  datamunge_stats_IntervalPlotOptions o = {0.9, 0.95, 10, 8, 12, {"x", 1}};
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  size_t i;
  for (i = 0; i < 60; ++i) x[i] = 10 + 2 * sin((double)i * 1.7);
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_OK(datamunge_stats_plot_statistical_intervals(&b, x, 60, &o));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Confidence, prediction and tolerance intervals"));
  CHECK(v.n_y_tick_labels == 5 && text_is(v.y_tick_labels[0], "sample (n = 60)"));
  CHECK(text_is(v.y_tick_labels[1], "95% CI for the mean") && text_is(v.y_tick_labels[3], "90%/95% normal tolerance"));
  CHECK(v.n_ablines == 3);
  CHECK(v.subtitle.size > 5 && memcmp(v.subtitle.data, "mean ", 5) == 0);
  CHECK(v.settings->y_min == 0.4 && v.settings->y_max == 5.5);
  CHECK_STATUS(datamunge_stats_plot_statistical_intervals(&b, x, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_statistical_intervals: need at least 3 observations");
  x[3] = NAN;
  CHECK_STATUS(datamunge_stats_plot_statistical_intervals(&b, x, 60, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_statistical_intervals: observations must be finite");
  datamunge_plot_RPlot_free(p);
  return check_finish();
}
