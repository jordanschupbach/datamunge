/** @file plot_test.c
 *  @brief The C plot scene API: settings, colour parsing, the owned plot and its view, the
 *         verbs (values, layer layout, validation messages) and the palettes. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static int text_eq(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}
static int same_rgb(datamunge_plot_RGB a, int r, int g, int b, double alpha) {
  return a.r == r && a.g == g && a.b == b && a.alpha == alpha;
}

int main(void) {
  /* ---- settings */
  datamunge_plot_PlotSettings s = DATAMUNGE_PLOT_PLOT_SETTINGS_INIT;
  CHECK(s.width == 960 && s.height == 640 && s.dpi == 96.0);
  CHECK(same_rgb(s.background, 255, 255, 255, 1.0) && same_rgb(s.axis_color, 55, 65, 81, 1.0));
  CHECK(s.show_grid && s.pretty_ticks && !s.has_x_limits && !s.hide_axes && s.tick_font_size == 12.0);
  CHECK(s.margin_left == 90.0 && s.margin_right == 24.0 && s.margin_top == 72.0 && s.margin_bottom == 84.0);
  CHECK_STATUS(datamunge_plot_PlotSettings_set_dpi(&s, 0.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dpi: resolution must be finite and positive");
  CHECK_OK(datamunge_plot_PlotSettings_set_dpi(&s, 300.0));
  CHECK(s.dpi == 300.0);
  CHECK_STATUS(datamunge_plot_PlotSettings_set_x_limits(&s, 1.0, 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::x_limits: require max_x > min_x");
  CHECK(!s.has_x_limits);
  CHECK_OK(datamunge_plot_PlotSettings_set_y_limits(&s, -1.0, 2.0));
  CHECK(s.has_y_limits && s.y_min == -1.0 && s.y_max == 2.0);
  CHECK_STATUS(datamunge_plot_PlotSettings_set_aspect(&s, -1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::aspect: ratio must be finite and nonnegative");
  CHECK_STATUS(datamunge_plot_PlotSettings_set_margins(&s, 1, 2, NAN, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::margins: margins must be finite and non-negative");
  CHECK(!s.has_margins);
  CHECK_STATUS(datamunge_plot_PlotSettings_set_tick_font_size(&s, INFINITY), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::tick_font_size: size must be positive and finite");
  datamunge_plot_PlotSettings_set_size(&s, 3, 4);
  CHECK(s.width == 3 && s.height == 4);

  /* ---- colours */
  datamunge_plot_RGB c;
  CHECK_OK(datamunge_plot_RGB_parse(datamunge_text_of("Grey"), &c));
  CHECK(same_rgb(c, 128, 128, 128, 1.0));
  CHECK_OK(datamunge_plot_RGB_parse(datamunge_text_of("transparent"), &c));
  CHECK(same_rgb(c, 0, 0, 0, 0.0));
  CHECK_OK(datamunge_plot_RGB_parse(datamunge_text_of("#FF8000"), &c));
  CHECK(same_rgb(c, 255, 128, 0, 1.0));
  CHECK_OK(datamunge_plot_RGB_parse(datamunge_text_of("#00ff0080"), &c));
  CHECK(same_rgb(c, 0, 255, 0, 128.0 / 255.0));
  CHECK_STATUS(datamunge_plot_RGB_parse(datamunge_text_of("#12345G"), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RGBA: unknown or malformed color #12345g");
  CHECK_STATUS(datamunge_plot_RGB_parse(datamunge_text_of("#+12345"), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_RGB_parse(datamunge_text_n(NULL, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RGBA: unknown or malformed color ");

  /* ---- owned plot, builder, view */
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(p);
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_eq(v.title, "datamunge plot") && text_eq(v.x_label, "x") && text_eq(v.y_label, "y"));
  CHECK(v.subtitle.size == 0 && v.n_series == 0 && v.settings->width == 960);

  CHECK_STATUS(datamunge_plot_marker(&b, DATAMUNGE_PLOT_MARKER_SQUARE), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "RPlot::marker: the last layer is not a scatter layer");

  const double x[3] = {1, 2, 3}, y[3] = {4, 5, 6};
  CHECK_STATUS(datamunge_plot_points(&b, x, 3, y, 2, datamunge_text_of(""), rgb(1, 2, 3), 4.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::points: x and y must have the same size");
  CHECK_STATUS(datamunge_plot_line(&b, x, 0, y, 0, datamunge_text_of(""), rgb(1, 2, 3), 2.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::line: series must not be empty");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0); /* failed verbs leave the plot unchanged */

  CHECK_OK(datamunge_plot_points(&b, x, 3, y, 3, datamunge_text_of("pts"), rgb(1, 2, 3), 5.0));
  CHECK_OK(datamunge_plot_marker(&b, DATAMUNGE_PLOT_MARKER_DIAMOND));
  CHECK_OK(datamunge_plot_line(&b, x, 3, y, 3, datamunge_text_of("ln"), rgb(9, 9, 9), 3.0));
  CHECK_STATUS(datamunge_plot_marker(&b, DATAMUNGE_PLOT_MARKER_SQUARE), DATAMUNGE_LOGIC_ERROR);
  const datamunge_plot_RGB pc[2] = {{10, 20, 30, 1.0}, {40, 50, 60, 0.5}};
  CHECK_STATUS(datamunge_plot_points_colored(&b, x, 3, y, 3, pc, 0, 4.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::points_colored: empty palette");
  CHECK_OK(datamunge_plot_points_colored(&b, x, 3, y, 3, pc, 2, 4.0));
  CHECK_OK(datamunge_plot_bars(&b, x, 3, y, 3, datamunge_text_of("b"), rgb(0, 0, 0), 0.5));
  const double out[2] = {9, -9};
  CHECK_OK(datamunge_plot_box(&b, 1.0, 0, 1, 2, 3, 4, out, 2, rgb(1, 1, 1), 0.6));
  CHECK_STATUS(datamunge_plot_text(&b, 0, 0, datamunge_text_of("t"), rgb(0, 0, 0), 12.0, 1.5),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::text: hjust must lie in [0, 1]");
  CHECK_OK(datamunge_plot_text(&b, 7, 8, datamunge_text_of("<&>"), rgb(0, 0, 0), 12.0, 0.0));
  CHECK_OK(datamunge_plot_polygon(&b, x, 3, y, 3, rgb(5, 5, 5), true));
  const double x1[2] = {10, 20}, y1[2] = {30, 40};
  CHECK_STATUS(datamunge_plot_segments(&b, x1, 2, y1, 2, x1, 1, y1, 2, rgb(0, 0, 0), 1.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::segments: x0, y0, x1, y1 must have the same size");
  CHECK_OK(datamunge_plot_segments(&b, x1, 2, y1, 2, y1, 2, x1, 2, rgb(0, 0, 0), 1.0));

  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 8);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[0].marker_shape == DATAMUNGE_PLOT_MARKER_DIAMOND);
  CHECK(text_eq(v.series[0].label, "pts") && v.series[0].marker_size == 5.0 && v.series[0].y[2] == 6.0);
  CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_LINE && v.series[1].stroke_width == 3.0);
  CHECK(v.series[2].n_point_colors == 2 && same_rgb(v.series[2].color, 10, 20, 30, 1.0));
  CHECK(v.series[3].kind == DATAMUNGE_PLOT_KIND_BAR && v.series[3].bar_width == 0.5);
  CHECK(v.series[4].kind == DATAMUNGE_PLOT_KIND_BOX && v.series[4].ny == 7 && v.series[4].y[5] == 9 &&
        v.series[4].y[6] == -9 && v.series[4].x[0] == 1.0);
  CHECK(v.series[5].kind == DATAMUNGE_PLOT_KIND_TEXT && v.series[5].text_hjust == 0.0 && v.series[5].marker_size == 12.0);
  CHECK(v.series[6].filled);
  CHECK(v.series[7].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[7].nx == 4 && v.series[7].x[0] == 10 &&
        v.series[7].x[1] == 30 && v.series[7].y[1] == 10);

  CHECK_OK(datamunge_plot_abline(&b, 1.0, 2.0, rgb(0, 0, 0), 1.0));
  CHECK_OK(datamunge_plot_abline_v(&b, 3.0, rgb(1, 0, 0), 2.0));
  /* qqline through the quartiles of 1..5 (type 7: 2 and 4). */
  const double d5[5] = {5, 1, 4, 2, 3};
  CHECK_OK(datamunge_plot_qqline(&b, d5, 5, rgb(0, 0, 0), 1.5));
  CHECK_STATUS(datamunge_plot_qqline(&b, d5, 1, rgb(0, 0, 0), 1.5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::qqline: data must have at least two values");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_ablines == 3 && !v.ablines[0].vertical && v.ablines[0].slope == 2.0 && v.ablines[1].vertical);
  CHECK_NEAR(v.ablines[2].value, 3.0, 1e-12);                       /* symmetric quartiles: intercept = median */
  CHECK_NEAR(v.ablines[2].slope, 2.0 / (2.0 * 0.6744897501960817), 1e-9);

  const datamunge_text labels[2] = {datamunge_text_of("A"), datamunge_text_of("B")};
  CHECK_STATUS(datamunge_plot_legend(&b, labels, 2, pc, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::legend: labels and colors must have the same size");
  CHECK_OK(datamunge_plot_legend(&b, labels, 2, pc, 2));
  const double tp[2] = {0.5, 1.5};
  CHECK_STATUS(datamunge_plot_x_ticks(&b, tp, 1, labels, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::x_ticks: positions and labels must have the same length");
  CHECK_OK(datamunge_plot_x_ticks(&b, tp, 2, labels, 2));
  CHECK_OK(datamunge_plot_y_tick_labels(&b, labels, 1));
  CHECK_OK(datamunge_plot_set_text(&b, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of("sub")));
  CHECK_OK(datamunge_plot_set_col(&b, rgb(7, 7, 7)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_legend == 2 && text_eq(v.legend_labels[1], "B") && same_rgb(v.legend_colors[1], 40, 50, 60, 0.5));
  CHECK(v.n_x_tick_labels == 2 && v.n_x_tick_positions == 2 && v.x_tick_positions[1] == 1.5);
  CHECK(v.n_y_tick_labels == 1 && v.n_y_tick_positions == 0 && text_eq(v.y_tick_labels[0], "A"));
  CHECK(text_eq(v.subtitle, "sub"));
  CHECK(same_rgb(v.series[2].color, 7, 7, 7, 1.0) && v.series[2].n_point_colors == 0);

  /* Clone is deep: changing the copy leaves the original. */
  datamunge_plot_RPlot* q = NULL;
  CHECK_OK(datamunge_plot_RPlot_clone(p, &q));
  datamunge_plot_PlotBuilder qb = datamunge_plot_RPlot_builder(q);
  CHECK_OK(datamunge_plot_set_text(&qb, DATAMUNGE_PLOT_TITLE, datamunge_text_of("copy")));
  CHECK_OK(datamunge_plot_set_col(&qb, rgb(1, 1, 1)));
  datamunge_plot_PlotView w;
  datamunge_plot_RPlot_view(q, &w);
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_eq(w.title, "copy") && text_eq(v.title, "datamunge plot"));
  CHECK(w.n_series == v.n_series && w.series[0].x != v.series[0].x && w.series[0].x[1] == 2.0);
  CHECK(same_rgb(v.series[0].color, 7, 7, 7, 1.0) && same_rgb(w.series[0].color, 1, 1, 1, 1.0));
  CHECK(w.n_legend == 2 && w.n_ablines == 3 && w.n_x_tick_positions == 2);
  datamunge_plot_RPlot_free(q);
  datamunge_plot_RPlot_free(p);
  datamunge_plot_RPlot_free(NULL);

  /* ---- static constructors */
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_plot_plot(&b, x, 3, y, 3, datamunge_text_of("z"), datamunge_text_of(""), rgb(0, 0, 0)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::plot: type must be one of \"p\", \"l\", \"b\"");
  CHECK_OK(datamunge_plot_plot(&b, x, 3, y, 3, datamunge_text_of("b"), datamunge_text_of("both"), rgb(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 2 && v.series[0].kind == DATAMUNGE_PLOT_KIND_LINE && text_eq(v.series[0].label, "both") &&
        v.series[1].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[1].label.size == 0);
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  const double hd[6] = {0, 1, 1, 2, 3, 10};
  CHECK_STATUS(datamunge_plot_hist(&b, hd, 6, 0, datamunge_text_of(""), rgb(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::hist: bins must be positive");
  const double bad[2] = {1, INFINITY};
  CHECK_STATUS(datamunge_plot_hist(&b, bad, 2, 3, datamunge_text_of(""), rgb(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::hist: data must be finite");
  CHECK_OK(datamunge_plot_hist(&b, hd, 6, 5, datamunge_text_of("h"), rgb(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 1 && v.series[0].nx == 5 && v.series[0].bar_width == 2.0 && v.series[0].x[0] == 1.0);
  CHECK(v.series[0].y[0] == 3 && v.series[0].y[1] == 2 && v.series[0].y[4] == 1); /* 10 lands in the last bin */
  CHECK(text_eq(v.title, "Histogram") && text_eq(v.y_label, "Frequency"));
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_plot_barplot(&b, x, 3, labels, 2, datamunge_text_of(""), rgb(0, 0, 0)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::barplot: names must match heights in size");
  CHECK_OK(datamunge_plot_barplot(&b, x, 2, labels, 2, datamunge_text_of(""), rgb(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 1 && v.series[0].x[1] == 1.0 && v.series[0].bar_width == 0.8 && v.n_x_tick_labels == 2);
  datamunge_plot_RPlot_free(p);

  /* Boxplot: 1..9 plus an outlier at 100. */
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  const double g0[10] = {100, 9, 8, 7, 6, 5, 4, 3, 2, 1};
  datamunge_cvec_f64 groups[2] = {datamunge_cvec_f64_of(g0, 10), datamunge_cvec_f64_of(g0, 0)};
  CHECK_STATUS(datamunge_plot_boxplot(&b, groups, 2, NULL, 0, rgb(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::boxplot: group must not be empty");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0);
  groups[1] = datamunge_cvec_f64_of(g0 + 1, 3);
  const datamunge_plot_RGB two[1] = {{3, 3, 3, 1.0}};
  CHECK_STATUS(datamunge_plot_boxplot_colors(&b, groups, 2, NULL, 0, two, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::boxplot: colors must not be empty");
  CHECK_OK(datamunge_plot_boxplot_colors(&b, groups, 2, labels, 2, pc, 2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 2 && v.series[0].ny == 6 && v.series[0].y[5] == 100.0);
  CHECK(v.series[0].y[0] == 1.0 && v.series[0].y[2] == 5.5 && v.series[0].y[4] == 9.0);
  CHECK(v.series[1].x[0] == 1.0 && v.series[1].y[2] == 8.0 && same_rgb(v.series[1].color, 40, 50, 60, 0.5));
  CHECK(v.n_x_tick_labels == 2);
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  const double pv[2] = {1, 3}, neg[2] = {1, -1};
  CHECK_STATUS(datamunge_plot_pie(&b, neg, 2, NULL, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::pie: values must be non-negative");
  CHECK_OK(datamunge_plot_pie(&b, pv, 2, labels, 2, NULL, 0));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 4 && v.series[0].nx == 26 && v.series[0].filled && same_rgb(v.series[0].color, 37, 99, 235, 1.0));
  CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_TEXT && v.series[1].marker_size == 13.0);
  CHECK_NEAR(v.series[0].y[1], 1.0, 1e-15); /* the first wedge starts at 12 o'clock */
  CHECK(v.settings->hide_axes && !v.settings->show_grid && v.settings->x_min == -1.4 && v.settings->y_max == 1.4);
  datamunge_plot_RPlot_free(p);

  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_OK(datamunge_plot_qqnorm(&b, d5, 5, datamunge_text_of("s"), rgb(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 1 && v.series[0].y[0] == 1.0 && v.series[0].y[4] == 5.0);
  CHECK_NEAR(v.series[0].x[2], 0.0, 1e-15);
  CHECK_NEAR(v.series[0].x[0], -1.2815515655446004, 1e-12); /* Phi^-1(0.1) */
  CHECK(text_eq(v.title, "Normal Q-Q"));
  datamunge_plot_RPlot_free(p);

  /* Image: 2 x 2 grid; equal colours in a column merge into one rectangle; NaN cells are skipped. */
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  const double ix[2] = {0, 1}, iy[3] = {0, 1, 2};
  const double z0[3] = {0, 0, 1}, z1[3] = {NAN, 1, 1};
  datamunge_cvec_f64 z[2] = {datamunge_cvec_f64_of(z0, 3), datamunge_cvec_f64_of(z1, 3)};
  CHECK_STATUS(datamunge_plot_image(&b, ix, 2, iy, 3, z, 1, NULL, 0, NAN, NAN), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::image: need at least 2 x and y centres and one row of z per x");
  CHECK_OK(datamunge_plot_image(&b, ix, 2, iy, 3, z, 2, NULL, 0, NAN, NAN));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 3);
  CHECK(v.series[0].x[0] == -0.5 && v.series[0].x[1] == 0.5 && v.series[0].y[0] == -0.5 && v.series[0].y[2] == 1.5);
  CHECK(v.series[2].y[0] == 0.5 && v.series[2].y[2] == 2.5);
  datamunge_plot_RPlot_free(p);

  /* ---- palettes */
  datamunge_plot_RGB pal[256];
  CHECK_STATUS(datamunge_plot_viridis_colors(0, pal), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "viridis_colors: n must be at least 1");
  CHECK_OK(datamunge_plot_viridis_colors(10, pal));
  CHECK(same_rgb(pal[0], 68, 1, 84, 1.0) && same_rgb(pal[9], 253, 231, 37, 1.0) && same_rgb(pal[4], 38, 130, 142, 1.0));
  CHECK_OK(datamunge_plot_diverging_colors(3, pal));
  CHECK(same_rgb(pal[0], 33, 102, 172, 1.0) && same_rgb(pal[1], 247, 247, 247, 1.0) && same_rgb(pal[2], 178, 24, 43, 1.0));
  CHECK_OK(datamunge_plot_terrain_colors(1, pal));
  CHECK(same_rgb(pal[0], 242, 242, 242, 1.0)); /* R: terrain.colors(1) == "#F2F2F2" */
  CHECK_OK(datamunge_plot_terrain_colors(12, pal));
  CHECK(same_rgb(pal[11], 242, 242, 242, 1.0));
  const double vals[4] = {0, NAN, 10, 5};
  datamunge_plot_RGB vc[4];
  CHECK_OK(datamunge_plot_value_colors(vals, 4, NULL, 0, NAN, NAN, vc));
  CHECK(same_rgb(vc[0], 68, 1, 84, 1.0) && same_rgb(vc[1], 190, 190, 190, 1.0) && same_rgb(vc[2], 253, 231, 37, 1.0));
  const datamunge_plot_RGB *dp = NULL;
  CHECK(datamunge_plot_default_palette(&dp) == 8 && same_rgb(dp[7], 161, 98, 7, 1.0));
  return check_finish();
}
