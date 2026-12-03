/* C tests for datamunge/stats/survey_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/survey_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static void test_domains(void) {
  double w[12], y[12];
  bool a[12], b[12];
  const bool* doms[2] = {a, b};
  const size_t sizes[2] = {12, 12};
  const datamunge_text names[2] = {{"north", 5}, {"south", 5}};
  datamunge_stats_SurveyDesign d;
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder bld;
  datamunge_plot_PlotView v;
  size_t i;
  for (i = 0; i < 12; ++i) w[i] = 2 + (double)(i % 3), y[i] = (double)i, a[i] = i < 6, b[i] = i >= 4;
  memset(&d, 0, sizeof d);
  d.weights = w, d.weight_count = 12, d.lonely_psu = DATAMUNGE_STATS_LONELY_PSU_FAIL, d.confidence = 0.95;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  bld = datamunge_plot_RPlot_builder(p);
  CHECK_OK(datamunge_stats_plot_survey_domains(&bld, &d, y, 12, doms, sizes, 2, names, 2, NULL, 0, datamunge_text_of("")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Domain estimates") && text_is(v.x_label, "Weighted mean"));
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "south (n = 8)") && text_is(v.y_tick_labels[1], "north (n = 6)"));
  CHECK(v.n_series == 8);
  CHECK(v.settings->has_margins && v.settings->margin_left == 114.5);
  CHECK_STATUS(datamunge_stats_plot_survey_domains(&bld, &d, y, 12, doms, sizes, 0, names, 0, NULL, 0, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_survey_domains: no domains");
  CHECK_STATUS(datamunge_stats_plot_survey_domains(&bld, &d, y, 11, doms, sizes, 2, names, 2, NULL, 0, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_survey_domains: one weight per unit");
  datamunge_plot_RPlot_free(p);
}

static void test_calibration(void) {
  const double base[4] = {1, 2, 3, 4}, g[4] = {0.9, 1.0, 1.1, 1.2}, cov[4] = {1, 2, 3, 4};
  double cw[4];
  datamunge_plot_RPlot *h = NULL, *s = NULL;
  datamunge_plot_PlotBuilder bh, bs;
  datamunge_plot_PlotView v;
  size_t i;
  for (i = 0; i < 4; ++i) cw[i] = base[i] * g[i];
  CHECK_OK(datamunge_plot_RPlot_create(&h));
  CHECK_OK(datamunge_plot_RPlot_create(&s));
  bh = datamunge_plot_RPlot_builder(h);
  bs = datamunge_plot_RPlot_builder(s);
  CHECK_OK(datamunge_stats_plot_calibration_factors(&bh, base, 4, g, 4, cw, 4, 0.8, INFINITY, 4));
  datamunge_plot_RPlot_view(h, &v);
  CHECK(text_is(v.title, "Calibration factors") && text_is(v.x_label, "g = calibrated / design weight (red: bounds)"));
  CHECK(v.n_series == 4 && v.n_ablines == 2);
  CHECK(v.subtitle.size > 10 && memcmp(v.subtitle.data, "g from 0.9 to 1.2; effective n 3.3", 34) == 0);
  CHECK_OK(datamunge_stats_plot_calibration_scatter(&bs, g, cov, 4, 0.8, INFINITY, datamunge_text_of("")));
  datamunge_plot_RPlot_view(s, &v);
  CHECK(text_is(v.title, "Factor against covariate") && text_is(v.x_label, "Covariate"));
  CHECK(v.n_ablines == 2);
  CHECK_STATUS(datamunge_stats_plot_calibration_factors(&bh, base, 4, g, 3, cw, 4, 0.8, INFINITY, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_calibration_weights: result is for a different number of units");
  CHECK_STATUS(datamunge_stats_plot_calibration_factors(&bh, base, 4, g, 4, cw, 4, 0.8, INFINITY, 2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_calibration_weights: one covariate value per unit");
  datamunge_plot_RPlot_free(h);
  datamunge_plot_RPlot_free(s);
}

int main(void) {
  test_domains();
  test_calibration();
  return check_finish();
}
