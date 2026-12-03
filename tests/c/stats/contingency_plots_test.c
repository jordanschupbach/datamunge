/* Tests for contingency_plots.h: Pearson residuals, mosaic, association and fourfold panels. */
#include <datamunge/stats/contingency_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static int text_has(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  size_t i;
  for (i = 0; i + n <= t.size; ++i)
    if (memcmp(t.data + i, s, n) == 0) return 1;
  return 0;
}

static void test_residuals(void) {
  const double t[4] = {10, 0, 0, 10};
  const double flat[6] = {5, 5, 5, 5, 5, 5};
  double r[6];
  CHECK_OK(datamunge_stats_pearson_residuals(t, 4, 2, 2, r));
  CHECK_NEAR(r[0], sqrt(5.0), 1e-12);
  CHECK_NEAR(r[1], -sqrt(5.0), 1e-12);
  CHECK_NEAR(r[0] + r[1] + r[2] + r[3], 0.0, 1e-12);
  CHECK_OK(datamunge_stats_pearson_residuals(flat, 6, 2, 3, r));
  CHECK(r[0] == 0 && r[5] == 0);
  CHECK_STATUS(datamunge_stats_pearson_residuals(t, 4, 2, 3, r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pearson_residuals: table size must be nrows × ncols");
  {
    const double neg[4] = {1, -1, 2, 3};
    CHECK_STATUS(datamunge_stats_pearson_residuals(neg, 4, 2, 2, r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "pearson_residuals: counts must be nonnegative");
  }
  {
    const double zero[4] = {0, 0, 0, 0};
    CHECK_STATUS(datamunge_stats_pearson_residuals(zero, 4, 2, 2, r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "pearson_residuals: empty table");
  }
}

static void test_mosaic(void) {
  const double t[4] = {10, 20, 30, 5};
  const datamunge_text rows[2] = {{"a", 1}, {"b", 1}}, cols[1] = {{"x", 1}};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_mosaic(&b, t, 4, 2, 2, rows, 2, NULL, 0, datamunge_text_of("row"),
                                       datamunge_text_of("col")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Mosaic plot"));
  CHECK(text_has(v.subtitle, "X² = "));
  CHECK(text_has(v.subtitle, "on 1 df"));
  CHECK(text_is(v.x_label, "row") && text_is(v.y_label, "col"));
  CHECK(v.n_series == 4);
  CHECK(v.n_x_tick_labels == 2 && text_is(v.x_tick_labels[1], "b"));
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "C2") && text_is(v.y_tick_labels[1], "C1"));
  CHECK(!v.settings->show_grid && v.settings->x_min == -0.01 && v.settings->y_max == 1.01);
  /* The tile widths add up to one minus the gap. */
  CHECK_NEAR(v.series[0].x[1] - v.series[0].x[0] + v.series[2].x[1] - v.series[2].x[0], 1 - 0.015, 1e-12);
  datamunge_plot_RPlot_free(plot);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_mosaic(&b, t, 4, 2, 2, NULL, 0, cols, 1, datamunge_text_of(""),
                                           datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_mosaic: wrong number of category names");
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(plot);
}

static void test_association(void) {
  const double t[6] = {10, 20, 30, 30, 20, 10};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_association(&b, t, 6, 2, 3, NULL, 0, NULL, 0, datamunge_text_of("r"),
                                            datamunge_text_of("c")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Association plot"));
  CHECK(text_is(v.x_label, "c") && text_is(v.y_label, "r"));
  /* Four nonzero bars (the middle column has zero residuals) and one baseline per row. */
  CHECK(v.n_series == 6);
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], "C3"));
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "R2"));
  datamunge_plot_RPlot_free(plot);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_association(&b, t, 5, 2, 3, NULL, 0, NULL, 0, datamunge_text_of(""),
                                                datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_association: table size must be nrows × ncols");
  datamunge_plot_RPlot_free(plot);
}

static void test_fourfold(void) {
  const double tables[8] = {20, 10, 10, 20, 5, 0, 5, 5};
  const datamunge_text rows[2] = {{"a", 1}, {"b", 1}}, cols[2] = {{"x", 1}, {"y", 1}};
  datamunge_plot_RPlot* plots[2] = {NULL, NULL};
  datamunge_plot_PlotBuilder b[2];
  datamunge_plot_PlotBuilder* ptrs[2] = {&b[0], &b[1]};
  datamunge_plot_PlotView v;
  size_t r = 0, c = 0;
  int i;
  for (i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
  }
  CHECK_OK(datamunge_stats_plot_fourfold(ptrs, tables, 2, NULL, 0, rows, 2, cols, 2, 0.95, 3, &r, &c));
  CHECK(r == 1 && c == 2);
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Stratum 1"));
  CHECK(text_is(v.subtitle, "odds ratio 4.00 [1.37, 11.70]"));
  CHECK(v.settings->hide_axes && v.settings->aspect == 1.0);
  /* Per quadrant: a sector and two rings, then the count; then the axes and three labels. */
  CHECK(v.n_series == 4 * 4 + 1 + 3);
  CHECK(v.series[3].kind == DATAMUNGE_PLOT_KIND_TEXT && text_is(v.series[3].label, "20"));
  CHECK(text_is(v.series[17].label, "x  |  y"));
  /* Diagonal quadrants are larger when the odds ratio exceeds 1. */
  CHECK(fabs(v.series[0].x[1]) + fabs(v.series[0].y[1]) > fabs(v.series[4].x[1]) + fabs(v.series[4].y[1]));
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.title, "Stratum 2"));
  CHECK(v.series[3].kind == DATAMUNGE_PLOT_KIND_TEXT && text_is(v.series[3].label, "5"));
  CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, tables, 0, NULL, 0, rows, 2, cols, 2, 0.95, 3, &r, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fourfold: no tables");
  CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, tables, 2, NULL, 0, rows, 1, cols, 2, 0.95, 3, &r, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fourfold: need two row and two column names");
  CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, tables, 2, NULL, 0, rows, 2, cols, 2, 1.0, 3, &r, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fourfold: confidence must lie in (0, 1)");
  CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, tables, 2, NULL, 0, rows, 2, cols, 2, 0.95, 0, &r, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fourfold: zero columns");
  CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, tables, 2, rows, 1, rows, 2, cols, 2, 0.95, 1, &r, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fourfold: wrong number of category names");
  {
    const double bad[4] = {0, 0, 1, 2};
    CHECK_STATUS(datamunge_stats_plot_fourfold(ptrs, bad, 1, NULL, 0, rows, 2, cols, 2, 0.95, 1, &r, &c),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_fourfold: a row or column is empty");
  }
  for (i = 0; i < 2; ++i) datamunge_plot_RPlot_free(plots[i]);
}

int main(void) {
  test_residuals();
  test_mosaic();
  test_association();
  test_fourfold();
  return check_finish();
}
