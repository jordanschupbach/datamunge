/* C tests for stats/equivalence_plots.h. */
#include <datamunge/stats/equivalence_plots.h>

#include "../check.h"

static datamunge_stats_EquivalenceInterval iv(const char* label, double e, double lo, double hi) {
  datamunge_stats_EquivalenceInterval r;
  r.label = datamunge_text_of(label), r.estimate = e, r.lower = lo, r.upper = hi;
  return r;
}

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_stats_EquivalenceInterval rows[3];
  rows[0] = iv("a", 0.02, -0.08, 0.12);
  rows[1] = iv("b", 0.3, 0.1, 0.5);
  rows[2] = iv("long label", 0.6, 0.4, 0.8);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_equivalence(&b, rows, 3, -0.2, 0.2, false, datamunge_text_of("")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Equivalence"));
  CHECK(text_is(v.subtitle, "1 equivalent, 1 inconclusive, 1 not equivalent"));
  CHECK(text_is(v.x_label, "Difference"));
  CHECK(v.y_label.size == 0);
  /* Region polygon, two margin segments, reference segment, then two layers per row. */
  CHECK(v.n_series == 3 + 2 * 3);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
  CHECK(v.series[3].color.r == 37);  /* row "a": equivalent, blue */
  CHECK(v.series[5].color.r == 107); /* row "b": inconclusive, grey */
  CHECK(v.series[7].color.r == 220); /* row "long label": not equivalent, red */
  CHECK(v.n_y_tick_labels == 3);
  CHECK(text_is(v.y_tick_labels[0], "long label"));
  CHECK(text_is(v.y_tick_labels[2], "a"));
  CHECK(v.settings->has_margins);
  CHECK_NEAR(v.settings->margin_left, 100.0, 0); /* 7 * 10 + 30 */
  CHECK(v.settings->has_y_limits);
  CHECK_NEAR(v.settings->y_min, -0.6, 0);
  CHECK_NEAR(v.settings->y_max, 2.9, 1e-15);
  /* lo = -0.2, hi = 0.8; pad 0.08 */
  CHECK_NEAR(v.settings->x_min, -0.28, 1e-15);
  CHECK_NEAR(v.settings->x_max, 0.88, 1e-15);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_equivalence(&b, rows, 1, -0.2, 0.2, true, datamunge_text_of("")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.x_label, "Ratio"));
  CHECK_NEAR(v.series[0].x[0], exp(-0.2), 0);
  CHECK_NEAR(v.settings->margin_left, 90.0, 0);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_equivalence(&b, rows, 0, -0.2, 0.2, false, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_equivalence: no intervals");
  CHECK_STATUS(datamunge_stats_plot_equivalence(&b, rows, 1, 0.2, 0.2, false, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_equivalence: margins must increase");
  rows[0] = iv("x", 0, 1, -1);
  CHECK_STATUS(datamunge_stats_plot_equivalence(&b, rows, 1, -0.2, 0.2, false, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_equivalence: interval limits reversed");
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
