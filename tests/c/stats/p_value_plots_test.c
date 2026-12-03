/* C tests for stats/p_value_plots.h. */
#include <datamunge/stats/p_value_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  const double p[5] = {0.001, 0.008, 0.039, 0.041, 0.6};
  const double e[5] = {2.0, -0.2, 1.5, -1.0, 0.1};
  const double bad[2] = {0.1, 1.5};

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_p_value_histogram(&b, p, 5, 4));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "P-value histogram"));
  /* bins [0, .25) holds 4, [.5, .75) holds 1: densities 3.2 and 0.8 */
  CHECK(v.n_series == 3);
  CHECK_NEAR(v.series[0].y[2], 3.2, 1e-15);
  CHECK_NEAR(v.series[1].y[2], 0.8, 1e-15);
  /* Storey pi0 at lambda 0.5 with add-one: (1 + 1) / (5 * 0.5) = 0.8 */
  CHECK(text_is(v.series[2].label, "estimated null level \xcf\x80" "0 = 0.8"));
  CHECK(text_is(v.subtitle, "5 tests; estimated null fraction 0.8"));
  CHECK_NEAR(v.settings->y_max, 3.84, 1e-14);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_benjamini_hochberg(&b, p, 5, 0.05));
  datamunge_plot_RPlot_view(plot, &v);
  /* thresholds .01 .02 .03 .04 .05: rejections up to rank 2 */
  CHECK(text_is(v.subtitle, "red: 2 of 5 rejected at FDR 0.05; line p = iq/m"));
  CHECK(v.n_series == 3 && v.series[1].nx == 3 && v.series[2].nx == 2);
  CHECK_NEAR(v.settings->y_min, log10(0.001 / 10) - 0.3, 1e-15);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_volcano(&b, e, 5, p, 5, 0.05, 0.5));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.subtitle, "1 of 5 discoveries at FDR 0.05 with |effect| \xe2\x89\xa5 0.5"));
  CHECK(v.n_ablines == 3);
  CHECK(v.n_series == 2 && v.series[1].nx == 1 && v.series[1].x[0] == 2.0);
  CHECK_NEAR(v.settings->y_max, (3 * 1.05 + 0.5) * 1.08, 1e-14);

  CHECK_STATUS(datamunge_stats_plot_volcano(&b, e, 4, p, 5, 0.05, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_volcano: one effect per p-value");
  CHECK_STATUS(datamunge_stats_plot_volcano(&b, e, 5, p, 5, 0.05, -1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_volcano: min_effect must be nonnegative");
  CHECK_STATUS(datamunge_stats_plot_benjamini_hochberg(&b, p, 5, 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_benjamini_hochberg: q must lie in (0, 1)");
  CHECK_STATUS(datamunge_stats_plot_p_value_histogram(&b, bad, 2, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_p_value_histogram: p-values must lie in [0, 1]");
  CHECK_STATUS(datamunge_stats_plot_p_value_histogram(&b, p, 0, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_p_value_histogram: no p-values");
  CHECK_STATUS(datamunge_stats_plot_p_value_histogram(&b, p, 5, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_p_value_histogram: need at least one bin");
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
