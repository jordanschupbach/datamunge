/** @file heatmap_test.c
 *  @brief Colour scales, pretty ticks, value labels, contour bands, heatmaps, colour bars and
 *         filled contours on an owned plot, with error messages. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include "../check.h"

#include <locale.h>
#include <math.h>
#include <string.h>

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  /* scales */
  datamunge_plot_RGB pal[2] = {{0, 0, 0, 1.0}, {200, 100, 50, 0.0}};
  datamunge_plot_ColorScale s;
  CHECK_OK(datamunge_plot_ColorScale_sequential(0.0, 10.0, pal, 2, &s));
  CHECK(!datamunge_plot_ColorScale_is_diverging(&s));
  CHECK(datamunge_plot_ColorScale_position(&s, 5.0) == 0.5);
  CHECK(datamunge_plot_ColorScale_position(&s, -3.0) == 0.0);
  CHECK(datamunge_plot_ColorScale_position(&s, 30.0) == 1.0);
  CHECK(isnan(datamunge_plot_ColorScale_position(&s, NAN)));
  datamunge_plot_RGB c;
  CHECK_OK(datamunge_plot_ColorScale_color(&s, 5.0, &c));
  CHECK(c.r == 100 && c.g == 50 && c.b == 25 && c.alpha == 0.5);
  CHECK_OK(datamunge_plot_ColorScale_color(&s, NAN, &c));
  CHECK(c.r == 190 && c.g == 190 && c.b == 190);
  CHECK(datamunge_plot_ColorScale_value_at(&s, 0.25) == 2.5);
  CHECK_STATUS(datamunge_plot_ColorScale_sequential(INFINITY, 1.0, NULL, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ColorScale::sequential: low must be finite");
  CHECK_STATUS(datamunge_plot_ColorScale_diverging(0.0, 1.0, 2.0, NULL, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ColorScale::diverging: center must lie in [low, high]");
  CHECK_OK(datamunge_plot_ColorScale_diverging(-2.0, 4.0, 0.0, pal, 2, &s));
  CHECK(datamunge_plot_ColorScale_is_diverging(&s));
  CHECK(datamunge_plot_ColorScale_position(&s, -1.0) == 0.25);
  CHECK(datamunge_plot_ColorScale_position(&s, 2.0) == 0.75);
  CHECK(datamunge_plot_ColorScale_value_at(&s, 0.75) == 2.0);
  datamunge_plot_ColorScale empty = datamunge_plot_ColorScale_default();
  CHECK_STATUS(datamunge_plot_ColorScale_color(&empty, 0.5, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ColorScale: palette is empty");
  const double vals[4] = {3.0, NAN, -1.0, INFINITY};
  double lo, hi;
  datamunge_plot_ColorScale_fit_range(vals, 4, &lo, &hi);
  CHECK(lo == -1.0 && hi == 3.0);
  datamunge_plot_ColorScale_fit_range(vals + 1, 1, &lo, &hi);
  CHECK(lo == 0.0 && hi == 1.0);
  CHECK(datamunge_plot_ColorScale_fit_diverging_half_width(vals, 4, 1.0) == 2.0);
  CHECK(datamunge_plot_ColorScale_fit_diverging_half_width(vals + 1, 1, 1.0) == 1.0);
  datamunge_plot_RGB white = {255, 255, 255, 1.0}, black = {0, 0, 0, 1.0};
  CHECK(datamunge_plot_contrasting_text(white).r == 17);
  CHECK(datamunge_plot_contrasting_text(black).r == 255);

  /* ticks and labels */
  double* ticks = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_plot_pretty_ticks(0.0, 1.0, 5, &ticks, &n));
  CHECK(n == 6 && ticks[0] == 0.0 && ticks[5] == 1.0);
  datamunge_free(ticks);
  CHECK_OK(datamunge_plot_pretty_ticks(7.0, 3.0, 2, &ticks, &n));
  CHECK(n == 2 && ticks[0] == 4.0 && ticks[1] == 6.0);
  datamunge_free(ticks);
  CHECK_OK(datamunge_plot_pretty_ticks(2.0, 2.0, 5, &ticks, &n));
  CHECK(n == 1 && ticks[0] == 2.0);
  datamunge_free(ticks);
  CHECK_OK(datamunge_plot_pretty_ticks(NAN, 2.0, 5, &ticks, &n));
  CHECK(n == 0 && ticks == NULL);
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(2.50, 2, buf, sizeof buf);
  CHECK_STR(buf, "2.5");
  datamunge_plot_format_value(-0.001, 2, buf, sizeof buf);
  CHECK_STR(buf, "0");
  datamunge_plot_format_value(NAN, 2, buf, sizeof buf);
  CHECK_STR(buf, "NA");
  datamunge_plot_format_value(1234.0, 0, buf, sizeof buf);
  CHECK_STR(buf, "1234");
  CHECK(datamunge_plot_format_value(1e308, 12, buf, sizeof buf) == 309 + 0);
  if (setlocale(LC_ALL, "de_DE.UTF-8") || setlocale(LC_ALL, "de_DE")) {
    datamunge_plot_format_value(1.25, 3, buf, sizeof buf);
    CHECK_STR(buf, "1.25");
    setlocale(LC_ALL, "C");
  }
  size_t band = 9;
  const double levels[3] = {0.0, 1.0, 2.0};
  CHECK_OK(datamunge_plot_contour_band(levels, 3, 1.5, &band));
  CHECK(band == 1);
  CHECK_OK(datamunge_plot_contour_band(levels, 3, 5.0, &band));
  CHECK(band == 1);
  CHECK_OK(datamunge_plot_contour_band(levels, 3, -5.0, &band));
  CHECK(band == 0);
  CHECK_STATUS(datamunge_plot_contour_band(levels, 1, 0.0, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "contour_band: need at least two levels");

  /* heatmap on an owned plot: 2 x 3 cells, 2 + 1 borders, colour bar of 64 steps + outline */
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  const double r0[3] = {1, 2, 3}, r1[3] = {4, 5, 6};
  datamunge_cvec_f64 rows[2] = {datamunge_cvec_f64_of(r0, 3), datamunge_cvec_f64_of(r1, 3)};
  datamunge_plot_HeatmapOptions ho = datamunge_plot_HeatmapOptions_default();
  datamunge_text cols[2] = {T("a"), T("b")};
  ho.col_labels = cols;
  ho.n_col_labels = 2;
  CHECK_STATUS(datamunge_plot_add_heatmap(&b, rows, 2, &ho), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_heatmap: need one column label per column");
  ho.n_col_labels = 0;
  ho.color_bar = false;
  CHECK_OK(datamunge_plot_heatmap(&b, rows, 2, &ho));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 7);
  CHECK(v.series[6].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[6].nx == 6);
  CHECK(v.settings->has_x_limits && v.settings->x_min == -0.5 && v.settings->x_max == 2.5);
  CHECK(v.title.size == 0 && !v.settings->show_grid);
  double bounds[4];
  datamunge_plot_data_bounds(&b, bounds);
  CHECK(bounds[0] == -0.5 && bounds[3] == 1.5);
  datamunge_plot_ColorScale bar_scale;
  CHECK_OK(datamunge_plot_ColorScale_sequential(1.0, 6.0, pal, 2, &bar_scale));
  datamunge_plot_ColorBarOptions bo = datamunge_plot_ColorBarOptions_default();
  bo.steps = 0;
  CHECK_STATUS(datamunge_plot_add_color_bar(&b, &bar_scale, &bo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_color_bar: steps must be positive");
  bo.steps = 64;
  CHECK_OK(datamunge_plot_add_color_bar(&b, &bar_scale, &bo));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 7 + 64 + 1 + 2 * 6); /* bands, outline, 6 ticks (segment + text) */
  CHECK(v.settings->x_max > 2.5);
  datamunge_plot_RPlot_free(plot);

  /* colour bar needs data */
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_plot_add_color_bar(&b, &bar_scale, &bo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_color_bar: plot has no data or limits");

  /* filled contours */
  const double x[3] = {0, 1, 2}, y[2] = {0, 1}, z0[2] = {0, 1}, z1[2] = {1, 2}, z2[2] = {2, 3};
  datamunge_cvec_f64 z[3] = {datamunge_cvec_f64_of(z0, 2), datamunge_cvec_f64_of(z1, 2), datamunge_cvec_f64_of(z2, 2)};
  datamunge_plot_FilledContourOptions fo = datamunge_plot_FilledContourOptions_default();
  CHECK_STATUS(datamunge_plot_add_filled_contours(&b, x, 3, y, 2, z, 2, &fo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "add_filled_contours: need at least 2 x and y values and one row of z per x");
  const double bad_levels[2] = {1.0, 1.0};
  fo.levels = bad_levels;
  fo.n_levels = 2;
  CHECK_STATUS(datamunge_plot_add_filled_contours(&b, x, 3, y, 2, z, 3, &fo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "add_filled_contours: levels must increase");
  fo.levels = NULL;
  fo.n_levels = 0;
  CHECK_OK(datamunge_plot_add_filled_contours(&b, x, 3, y, 2, z, 3, &fo));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series > 4);
  CHECK(v.settings->x_min == 0.0 && v.settings->x_max == 2.0 && v.settings->y_max == 1.0);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
