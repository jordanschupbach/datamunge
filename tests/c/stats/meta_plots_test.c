/* C tests for stats/meta_plots.h. */
#include <datamunge/stats/meta_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  const double y[4] = {0.2, 0.5, -0.1, 0.4}, var[4] = {0.04, 0.09, 0.04, 0.01};
  const datamunge_text labels[4] = {{"A", 1}, {"B", 1}, {"C", 1}, {"D", 1}};
  const double te[3] = {5, 10, 2}, ts[3] = {50, 100, 40}, ce[3] = {10, 12, 4}, cs[3] = {50, 100, 40};
  datamunge_stats_RandomEffectsOptions o = datamunge_stats_RandomEffectsOptions_default();
  datamunge_stats_MetaAnalysis fit = {0};

  CHECK_OK(datamunge_stats_common_effect_meta(y, 4, var, 4, 0.95, &fit));
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_forest(&b, y, 4, var, 4, &fit, labels, 4, false, datamunge_text_of(""), 0.95));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Forest plot"));
  CHECK(v.n_series == 2 * 4 + 1 + 2); /* study intervals and squares, diamond, zero and pooled lines */
  CHECK(v.n_y_tick_labels == 5 && text_is(v.y_tick_labels[0], "Common effect"));
  CHECK(text_is(v.x_label, "Effect"));
  CHECK(v.settings->margin_left == 6.5 * 13 + 30); /* "Common effect" */
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_funnel(&b, y, 4, var, 4, fit.estimate, true));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Contour-enhanced funnel plot"));
  CHECK(v.n_series == 6 + 3);
  CHECK(v.n_y_tick_labels >= 3 && text_is(v.y_tick_labels[0], "0"));
  CHECK(v.n_x_tick_labels >= 3); /* ratio ticks */
  CHECK_NEAR(v.settings->y_min, -0.3 * 1.08, 1e-15);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_MetaAnalysis_clear(&fit);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_baujat(&b, y, 4, var, 4, NULL, 0));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Baujat plot"));
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[0].nx == 4);
  CHECK_STATUS(datamunge_stats_plot_baujat(&b, y, 2, var, 2, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_baujat: need at least 3 studies");
  CHECK_STATUS(datamunge_stats_plot_baujat(&b, y, 4, var, 3, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_baujat: one variance per effect");
  CHECK_STATUS(datamunge_stats_plot_galbraith(&b, y, 4, var, 4, labels, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_galbraith: one label per study");
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_galbraith(&b, y, 4, var, 4, labels, 4));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Galbraith plot"));
  CHECK(text_is(v.series[1].label, "common effect 0.298"));
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_labbe(&b, te, 3, ts, 3, ce, 3, cs, 3, 0.6, false));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "L'Abb\xc3\xa9 plot"));
  CHECK(text_is(v.series[1].label, "pooled risk ratio 0.6"));
  CHECK(v.settings->x_min == 0);
  CHECK_STATUS(datamunge_stats_plot_labbe(&b, te, 3, ts, 3, ce, 3, cs, 2, 0.6, false), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_labbe: four columns of equal, positive length");
  CHECK_STATUS(datamunge_stats_plot_labbe(&b, ce, 3, ts, 3, te, 3, ts, 3, NAN, false), DATAMUNGE_OK);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_leave_one_out(&b, y, 4, var, 4, &o, NULL, 0, false));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Leave-one-out meta-analysis"));
  CHECK(v.n_y_tick_labels == 4 && text_is(v.y_tick_labels[0], "without Study 4"));
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_cumulative_meta(&b, y, 4, var, 4, &o, labels, 4, false));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Cumulative meta-analysis"));
  CHECK(v.n_y_tick_labels == 4 && text_is(v.y_tick_labels[3], "A") && text_is(v.y_tick_labels[0], "+ D"));
  CHECK(v.n_series == 2 * 4 + 1);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
