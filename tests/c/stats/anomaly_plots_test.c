/* C tests for stats/anomaly_plots.h. */
#include <datamunge/stats/anomaly_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double s[4] = {0.1, 0.2, 0.9, 0.3};
  const int labels[4] = {0, 0, 1, 1};
  datamunge_stats_AnomalyPlotOptions o = datamunge_stats_AnomalyPlotOptions_default();
  datamunge_plot_RPlot *l = NULL, *r = NULL;
  datamunge_plot_PlotBuilder bl, br;
  datamunge_plot_PlotView v;
  double total = 0;
  size_t i;
  CHECK_OK(datamunge_plot_RPlot_create(&l));
  CHECK_OK(datamunge_plot_RPlot_create(&r));
  bl = datamunge_plot_RPlot_builder(l);
  br = datamunge_plot_RPlot_builder(r);
  o.labels = labels, o.n_labels = 4, o.bins = 4;
  CHECK_OK(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 4, 0.5, &o));
  datamunge_plot_RPlot_view(l, &v);
  CHECK(text_is(v.title, "Anomaly scores"));
  CHECK(text_is(v.subtitle, "1 of 4 above the threshold 0.5; precision 1, recall 0.5"));
  CHECK(text_is(v.x_label, "case") && text_is(v.y_label, "anomaly score"));
  /* line, known anomalies, scores, flagged, threshold */
  CHECK(v.n_series == 5);
  CHECK(text_is(v.series[1].label, "known anomaly") && v.series[1].nx == 2);
  CHECK(text_is(v.series[3].label, "flagged") && v.series[3].nx == 1 && v.series[3].y[0] == 0.9);
  CHECK(v.series[4].x[0] == 0 && v.series[4].x[1] == 3);
  CHECK(v.settings->has_y_limits);
  CHECK_NEAR(v.settings->y_min, 0.1 - 0.05 * 0.8, 1e-15);
  datamunge_plot_RPlot_view(r, &v);
  CHECK(text_is(v.subtitle, "above the threshold: 0.0% of normal, 50.0% of anomalous cases"));
  CHECK(v.n_series == 3 && v.series[0].nx == 4);
  /* densities integrate to one */
  for (i = 0; i < 4; ++i) total += v.series[0].y[i] * 0.2;
  CHECK_NEAR(total, 1.0, 1e-12);
  datamunge_plot_RPlot_free(l);
  datamunge_plot_RPlot_free(r);

  CHECK_OK(datamunge_plot_RPlot_create(&l));
  CHECK_OK(datamunge_plot_RPlot_create(&r));
  bl = datamunge_plot_RPlot_builder(l);
  br = datamunge_plot_RPlot_builder(r);
  CHECK_OK(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 4, 0.5, NULL));
  datamunge_plot_RPlot_view(r, &v);
  CHECK(text_is(v.subtitle, "threshold at the 75.0% point of the scores"));
  CHECK(text_is(v.series[0].label, "all cases") && v.series[0].nx == 30);
  CHECK_STATUS(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 0, 0.5, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_anomaly_scores: no scores");
  o.n_labels = 3;
  CHECK_STATUS(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 4, 0.5, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_anomaly_scores: labels and x need one entry per score");
  o.n_labels = 4, o.bins = 0;
  CHECK_STATUS(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 4, 0.5, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_anomaly_scores: bins must be positive");
  CHECK_STATUS(datamunge_stats_plot_anomaly_scores(&bl, &br, s, 4, NAN, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_anomaly_scores: threshold must be finite");
  {
    const double bad[2] = {1, INFINITY};
    CHECK_STATUS(datamunge_stats_plot_anomaly_scores(&bl, &br, bad, 2, 0.5, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_anomaly_scores: scores must be finite");
  }
  datamunge_plot_RPlot_free(l);
  datamunge_plot_RPlot_free(r);
  return check_finish();
}
