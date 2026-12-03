/** @file multiple_comparison_plots_test.c
 *  @brief C tests for datamunge/stats/multiple_comparison_plots.h. */
#include "../check.h"

#include <datamunge/stats/multiple_comparison_plots.h>

#include <math.h>

/** @brief Whether @p t equals the C string @p s. */
static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static void test_intervals(void) {
  datamunge_stats_SimultaneousInterval iv[2];
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  iv[0].label = datamunge_text_of("b - a"), iv[0].estimate = 1, iv[0].lower = 0.2, iv[0].upper = 1.8;
  iv[0].p_adjusted = 0.01;
  iv[1].label = datamunge_text_of("c - a"), iv[1].estimate = 0.3, iv[1].lower = -0.5, iv[1].upper = INFINITY;
  iv[1].p_adjusted = 0.6;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_stats_plot_simultaneous_intervals(&b, iv, 0, 0.95, datamunge_text_of("t"), datamunge_text_of("x")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_simultaneous_intervals: no intervals");
  CHECK_STATUS(datamunge_stats_plot_simultaneous_intervals(&b, iv, 2, 1, datamunge_text_of("t"), datamunge_text_of("x")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_simultaneous_intervals: confidence must lie in (0, 1)");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0 && v.n_ablines == 0);
  CHECK_OK(datamunge_stats_plot_simultaneous_intervals(&b, iv, 2, 0.95, datamunge_text_of("Family"),
                                                       datamunge_text_of("Difference")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Family") && text_is(v.x_label, "Difference") && v.y_label.size == 0);
  CHECK(text_is(v.subtitle, "red: 1 of 2 exclude 0 (95% family-wise)"));
  /* Row 0: bar + 2 caps; row 1: bar + lower cap (open upper end); then red and grey points. */
  CHECK(v.n_series == 7 && v.n_ablines == 1);
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "c - a") && text_is(v.y_tick_labels[1], "b - a"));
  CHECK(v.settings->margin_left == 90 && v.settings->margin_top == 72);
  CHECK_NEAR(v.settings->x_min, -0.5 - 0.08 * 2.3, 1e-15);
  CHECK_NEAR(v.settings->x_max, 1.8 + 0.08 * 2.3, 1e-15);
  CHECK(v.settings->y_min == -0.6 && v.settings->y_max == 2.1);
  if (v.n_series == 7) {
    CHECK(v.series[0].y[0] == 1 && v.series[0].color.r == 220);
    CHECK(v.series[3].x[0] == -0.5 && v.series[3].color.r == 107);
  }
  iv[1].estimate = NAN;
  CHECK_STATUS(datamunge_stats_plot_simultaneous_intervals(&b, iv, 2, 0.95, datamunge_text_of("t"), datamunge_text_of("x")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_simultaneous_intervals: NaN estimate");
  datamunge_plot_RPlot_free(p);
}

static void test_families(void) {
  datamunge_stats_DunnettComparison d[2] = {{1, 2.0, 0.5, 4.0, 0.001, 1.0, 3.0}, {2, 0.1, 0.5, 0.2, 0.9, -1.0, 1.2}};
  datamunge_stats_GamesHowellComparison gh[1] = {{1, 0, 1.5, 3.0, 0.5, 2.5, 0.02}};
  const datamunge_text names[3] = {{"ctl", 3}, {"low", 3}, {"high", 4}};
  const double values[] = {1, 2, 3, 4, 6, 9, 2, 3, 5};
  const size_t sizes[] = {3, 3, 3};
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_stats_plot_dunnett(&b, d, 2, names, 2, 0, 0.95), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_dunnett: too few names");
  CHECK_OK(datamunge_stats_plot_dunnett(&b, d, 2, names, 3, 0, 0.95));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Dunnett comparisons with control") && text_is(v.x_label, "Difference in means"));
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "high - ctl") && text_is(v.y_tick_labels[1], "low - ctl"));
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_OK(datamunge_stats_plot_games_howell(&b, gh, 1, NULL, 0, 0.9));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Games-Howell comparisons") && v.n_y_tick_labels == 1 && text_is(v.y_tick_labels[0], "2 - 1"));
  CHECK(text_is(v.subtitle, "red: 1 of 1 exclude 0 (90% family-wise)"));
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_stats_plot_dunn(&b, values, 9, sizes, 3, NULL, 0, 1.5, DATAMUNGE_STATS_P_ADJUST_HOLM),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_dunn: confidence must lie in (0, 1)");
  CHECK_STATUS(datamunge_stats_plot_dunn(&b, values, 9, sizes, 3, names, 1, 0.95, DATAMUNGE_STATS_P_ADJUST_HOLM),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_dunn: too few names");
  CHECK_OK(datamunge_stats_plot_dunn(&b, values, 9, sizes, 3, NULL, 0, 0.95, DATAMUNGE_STATS_P_ADJUST_HOLM));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Dunn rank comparisons") && text_is(v.x_label, "Difference in mean ranks"));
  CHECK(text_is(v.subtitle, "red: adjusted p < 0.05; 95% Bonferroni intervals"));
  CHECK(v.n_y_tick_labels == 3);
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_intervals();
  test_families();
  return check_finish();
}
