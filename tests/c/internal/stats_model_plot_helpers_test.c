/** @file stats_model_plot_helpers_test.c
 *  @brief C tests for the private src/datamunge/stats/detail/model_plot_helpers.h. */
#include "../../../src/datamunge/stats/detail/model_plot_helpers.h"
#include "../check.h"

#include <math.h>
#include <string.h>

static void test_numeric(void) {
  /* y = 1 + 2x exactly, plus an aliased (duplicate) column that gets coefficient zero. */
  const double r0[3] = {1, 0, 0}, r1[3] = {1, 1, 1}, r2[3] = {1, 2, 2}, r3[3] = {1, 3, 3};
  const datamunge_cvec_f64 x[4] = {{r0, 3, 1}, {r1, 3, 1}, {r2, 3, 1}, {r3, 3, 1}};
  const double y[5] = {1, 3, 5, 7, 42};
  double b[3], e[5];
  CHECK_OK(datamunge_stats_detail_least_squares(x, 4, y, 5, b, e));
  CHECK_NEAR(b[0], 1.0, 1e-12);
  CHECK_NEAR(b[1], 2.0, 1e-12);
  CHECK(b[2] == 0.0);
  CHECK_NEAR(e[3], 0.0, 1e-12);
  CHECK(e[4] == 42);
  CHECK_STATUS(datamunge_stats_detail_least_squares(x, 4, y, 3, b, e), DATAMUNGE_INVALID_ARGUMENT);

  const double a0[2] = {2, 0}, a1[2] = {0, 4};
  const datamunge_cvec_f64 a[2] = {{a0, 2, 1}, {a1, 2, 1}};
  double inv[4];
  CHECK_OK(datamunge_stats_detail_inverse(a, 2, "glm", inv));
  CHECK(inv[0] == 0.5 && inv[1] == 0 && inv[2] == 0 && inv[3] == 0.25);
  const double s0[2] = {1, 2}, s1[2] = {2, 4};
  const datamunge_cvec_f64 sing[2] = {{s0, 2, 1}, {s1, 2, 1}};
  CHECK_STATUS(datamunge_stats_detail_inverse(sing, 2, "glm", inv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "glm: singular information matrix");
  /* Pivoting: [[0, 1], [1, 0]] is its own inverse. */
  const double p0[2] = {0, 1}, p1[2] = {1, 0};
  const datamunge_cvec_f64 perm[2] = {{p0, 2, 1}, {p1, 2, 1}};
  CHECK_OK(datamunge_stats_detail_inverse(perm, 2, "x", inv));
  CHECK(inv[0] == 0 && inv[1] == 1 && inv[2] == 1 && inv[3] == 0);

  double xtx[9];
  CHECK_OK(datamunge_stats_detail_crossprod(x, 4, xtx));
  CHECK(xtx[0] == 4 && xtx[1] == 6 && xtx[4] == 14 && xtx[8] == 14);
  const double v[2] = {1, 2};
  CHECK(datamunge_stats_detail_quad(a, v, 2) == 18.0);

  const double fm[4] = {1, NAN, 3, INFINITY};
  CHECK(datamunge_stats_detail_finite_mean(fm, 4) == 2.0);
  CHECK(isnan(datamunge_stats_detail_finite_mean(fm + 1, 1)));

  double ex[5], ey[5];
  CHECK(datamunge_stats_detail_ellipse_points(1, 2, 1, 0, 4, 1, 4, ex, ey) == 5);
  /* Major axis along y (s22 > s11): radius 2 along y, 1 along x. */
  CHECK_NEAR(ex[0], 1.0, 1e-12);
  CHECK_NEAR(ey[0], 4.0, 1e-12);
  CHECK_NEAR(ex[1], 0.0, 1e-12);
  CHECK_NEAR(ey[1], 2.0, 1e-12);
  CHECK(datamunge_stats_detail_ellipse_points(0, 0, 1, 0, 1, 1, -1, ex, ey) == 0);

  double ls[3];
  datamunge_stats_detail_linspace(0, 1, 3, ls);
  CHECK(ls[0] == 0 && ls[1] == 0.5 && ls[2] == 1);
  datamunge_stats_detail_linspace(7, 9, 1, ls);
  CHECK(ls[0] == 7);
  CHECK(datamunge_stats_detail_grid_cols(0) == 1 && datamunge_stats_detail_grid_cols(3) == 3 &&
        datamunge_stats_detail_grid_cols(4) == 2 && datamunge_stats_detail_grid_cols(9) == 3);
  const double ox[3] = {2, -2, 8};
  CHECK(datamunge_stats_detail_label_offset(ox, 3) == 0.035 * 10);
  CHECK(datamunge_stats_detail_label_offset(ox, 0) == 0.0);
  CHECK(datamunge_stats_detail_label_offset(ox, 1) == 0.035 * 1e-12);

  const double sx[2] = {0, 0};
  double sy[2] = {0, 0};
  CHECK_OK(datamunge_stats_detail_spread_labels(sx, 2, sy, 2, 1, 1));
  CHECK(sy[1] - sy[0] >= 1 && sy[0] < 0 && sy[1] > 0);
  CHECK_STATUS(datamunge_stats_detail_spread_labels(sx, 2, sy, 1, 1, 1), DATAMUNGE_INVALID_ARGUMENT);
}

static void test_levels(void) {
  const datamunge_text l[5] = {{"b", 1}, {"a", 1}, {"b", 1}, {"ab", 2}, {"", 0}};
  size_t order[5], n = 0;
  CHECK_OK(datamunge_stats_detail_sorted_levels(l, 5, order, &n));
  CHECK(n == 4 && order[0] == 4 && order[1] == 1 && order[2] == 3 && order[3] == 0);
}

static void test_builders(void) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(p);
  const datamunge_text rows[2] = {{"short", 5}, {"\xC3\xA9tiquette tr\xC3\xA8s longue", 23}};
  CHECK_OK(datamunge_stats_detail_fit_row_labels(&b, rows, 1, false));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  CHECK(!v.settings->has_margins);
  CHECK_OK(datamunge_stats_detail_fit_row_labels(&b, rows, 2, true));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.settings->has_margins && v.settings->margin_left == 6.5 * 21 + 40 && v.settings->margin_top == 96);

  const double vals[3] = {1, -2, 3};
  const datamunge_plot_RGB colors[2] = {DATAMUNGE_STATS_PLOT_BLUE, DATAMUNGE_STATS_PLOT_RED};
  CHECK_OK(datamunge_stats_detail_hbars(&b, vals, 3, colors, 2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 3 && v.series[1].x[1] == -2 && v.series[1].y[0] == 1 - 0.35 && v.series[2].color.r == 37);
  CHECK_STATUS(datamunge_stats_detail_hbars(&b, vals, 3, colors, 0), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_stats_detail_label_rows(&b, rows, 2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_y_tick_labels == 2 && v.n_y_tick_positions == 2 && v.y_tick_positions[1] == 1);
  CHECK(v.settings->y_min == -0.7 && v.settings->y_max == 2 - 0.3);

  const double lx[4] = {0, 1, 2, 10}, ly[4] = {3, -5, 4, 5};
  const datamunge_text names[4] = {{"a", 1}, {"b", 1}, {"c", 1}, {"d", 1}};
  CHECK_OK(datamunge_stats_detail_label_beyond(&b, lx, 4, ly, 4, 3.5, names, 4, true, 2));
  datamunge_plot_RPlot_view(p, &v);
  /* |y| > 3.5: b (5), c (4), d (5); the two largest, ties in input order: b then d. */
  CHECK(v.n_series == 5 && v.series[3].label.data[0] == 'b' && v.series[4].label.data[0] == 'd');
  CHECK(v.series[3].x[0] == 1 + 0.035 * 10 && v.series[3].marker_size == 10 && v.series[3].color.r == 17);
  CHECK_OK(datamunge_stats_detail_label_beyond(&b, lx, 4, ly, 4, 4.5, names, 4, false, 5));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 6 && v.series[5].label.data[0] == 'd');
  CHECK_STATUS(datamunge_stats_detail_label_beyond(&b, lx, 4, ly, 4, 4.5, names, 2, false, 5),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_numeric();
  test_levels();
  test_builders();
  return check_finish();
}
