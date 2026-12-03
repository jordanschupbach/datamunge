/* C tests for stats/extremal_plots.h. */
#include <datamunge/stats/extremal_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  /* exceedances of 1 at 2, 3 (cluster 0), 7 (cluster 1) with r = 1 */
  const double data[10] = {0, 0.5, 2, 3, 0, 0, 0, 1.5, 0, 0};
  const double th[3] = {0.4, 1.0, 1.8};
  datamunge_stats_ExtremalIndexOptions o = {DATAMUNGE_STATS_EXTREMAL_RUNS, 1, 0, 0.95, 1};

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_clusters(&b, data, 10, 1.0, 1, 0, (size_t)-1));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Exceedance clusters"));
  CHECK(text_is(v.subtitle, "u = 1, r = 1: 3 exceedances in 2 clusters (whole series: 3 in 2)"));
  /* two span bands, the series, blue/red/maxima points and the repeated blue/red layers */
  CHECK(v.n_series == 2 + 1 + 5);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].x[0] == 1.5 && v.series[0].x[1] == 3.5);
  CHECK(v.series[1].color.r == 220);
  CHECK(text_is(v.series[3].label, "exceedances (alternate clusters)") && v.series[3].nx == 2);
  CHECK(v.series[4].nx == 1 && v.series[4].x[0] == 7);
  CHECK(text_is(v.series[5].label, "cluster maximum") && v.series[5].y[0] == 3 && v.series[5].y[1] == 1.5);
  CHECK(v.n_ablines == 1 && v.ablines[0].value == 1.0);
  CHECK_NEAR(v.settings->y_min, -0.09, 1e-15);
  CHECK_NEAR(v.settings->y_max, 3.66, 1e-15);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_clusters(&b, data, 10, 1.0, 1, 5, 9));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.subtitle, "u = 1, r = 1: 1 exceedances in 1 clusters (whole series: 3 in 2)"));
  CHECK_STATUS(datamunge_stats_plot_clusters(&b, data, 10, 1.0, 1, 10, 20), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_clusters: empty window");
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_extremal_index(&b, data, 10, th, 3, &o));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Extremal index against threshold"));
  CHECK(text_is(v.subtitle, "runs (r = 1) estimator; 1 = no clustering"));
  CHECK(text_is(v.y_label, "\xce\xb8"));
  CHECK(v.n_series == 2 && v.series[0].kind == DATAMUNGE_PLOT_KIND_LINE && v.series[0].nx == 3);
  CHECK(v.settings->y_max == 1.1);
  datamunge_plot_RPlot_free(plot);

  o.method = DATAMUNGE_STATS_EXTREMAL_INTERVALS, o.bootstrap = 20;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_extremal_index(&b, data, 10, th, 3, &o));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.subtitle, "intervals estimator, 95% cluster bootstrap; 1 = no clustering"));
  CHECK(v.n_series == 3 && v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
  CHECK_STATUS(datamunge_stats_plot_extremal_index(&b, data, 10, th, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_extremal_index: need at least two thresholds");
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
