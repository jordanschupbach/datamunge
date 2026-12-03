/** @file chart_layers_test.c
 *  @brief Chart layers over a C-owned plot: geometry of each layer, validation messages, and
 *         that a verb failing validation leaves the plot unchanged. */
#include <datamunge/plot/chart_layers.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_plot_RGB col(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

static datamunge_text T(const char* s) { return datamunge_text_of(s); }

static size_t count(datamunge_plot_RPlot* p) {
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  return v.n_series;
}

static datamunge_plot_DataSeriesView layer(datamunge_plot_RPlot* p, size_t i) {
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  return v.series[i];
}

static int same(const double* a, const double* b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) return 0;
  }
  return 1;
}

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

static void test_lines_and_segments(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double x[3] = {0, 1, 2}, y[3] = {1, 3, 2};
  CHECK_OK(datamunge_plot_steps(&b, x, 3, y, 3, T("s"), col(1, 2, 3), 2.0));
  datamunge_plot_DataSeriesView s = layer(p, 0);
  const double sx[5] = {0, 1, 1, 2, 2}, sy[5] = {1, 1, 3, 3, 2};
  CHECK(s.kind == DATAMUNGE_PLOT_KIND_LINE && s.nx == 5 && same(s.x, sx, 5) && same(s.y, sy, 5));
  CHECK(s.label.size == 1 && s.label.data[0] == 's');

  CHECK_OK(datamunge_plot_stems(&b, x, 3, y, 3, -1.0, col(0, 0, 0), 3.0));
  s = layer(p, 1);
  const double tx[6] = {0, 0, 1, 1, 2, 2}, ty[6] = {-1, 1, -1, 3, -1, 2};
  CHECK(s.kind == DATAMUNGE_PLOT_KIND_SEGMENT && s.nx == 6 && same(s.x, tx, 6) && same(s.y, ty, 6));
  CHECK(s.stroke_width == 3.0);

  CHECK_OK(datamunge_plot_lollipop(&b, x, 3, y, 3, 0.0, col(0, 0, 0), 5.0));
  CHECK(count(p) == 4 && layer(p, 2).stroke_width == 1.5 && layer(p, 3).kind == DATAMUNGE_PLOT_KIND_SCATTER &&
        layer(p, 3).marker_size == 5.0);

  const double lo[3] = {0, 1, 1}, hi[3] = {2, 3, 4};
  CHECK_OK(datamunge_plot_error_bars(&b, x, 3, lo, 3, hi, 3, 0.5, col(0, 0, 0), 2.0));
  s = layer(p, 4);
  CHECK(s.nx == 18 && s.x[2] == -0.25 && s.x[3] == 0.25 && s.y[2] == 0 && s.y[4] == 2);

  const double dx[3] = {1, 0, 0}, dy[3] = {0, 0, 2};
  CHECK_OK(datamunge_plot_arrows(&b, x, 3, y, 3, dx, 3, dy, 3, 0.5, col(0, 0, 0), 1.0));
  s = layer(p, 5);
  CHECK(s.nx == 12); /* two arrows of three segments; the zero vector is skipped */
  CHECK(s.x[1] == 1 && s.y[1] == 1 && s.x[3] == 0.5 && s.y[3] == 0.75);
  datamunge_plot_RPlot_free(p);
}

static void test_areas_and_rectangles(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double x[2] = {0, 1}, lo[2] = {0, 1}, hi[2] = {2, 3};
  CHECK_OK(datamunge_plot_ribbon(&b, x, 2, lo, 2, hi, 2, col(1, 1, 1)));
  datamunge_plot_DataSeriesView s = layer(p, 0);
  const double rx[4] = {0, 1, 1, 0}, ry[4] = {2, 3, 1, 0};
  CHECK(s.kind == DATAMUNGE_PLOT_KIND_POLYGON && s.filled && same(s.x, rx, 4) && same(s.y, ry, 4));
  double ox[4] = {9, 9, 9, 9}, oy[4] = {9, 9, 9, 9};
  CHECK_OK(datamunge_plot_ribbon_outline(x, 2, lo, 2, hi, 2, ox, oy));
  CHECK(same(ox, rx, 4) && same(oy, ry, 4));
  const double inverted[2] = {5, 5};
  CHECK_STATUS(datamunge_plot_ribbon_outline(x, 2, inverted, 2, hi, 2, ox, oy), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ribbon: lower exceeds upper");
  ox[0] = 9;
  CHECK_STATUS(datamunge_plot_ribbon_outline(x, 2, lo, 1, hi, 2, ox, oy), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(ox[0] == 9); /* untouched on failure */
  CHECK_OK(datamunge_plot_area(&b, x, 2, hi, 2, -1.0, col(1, 1, 1)));
  s = layer(p, 1);
  const double ax[4] = {0, 1, 1, 0}, ay[4] = {2, 3, -1, -1};
  CHECK(same(s.x, ax, 4) && same(s.y, ay, 4));

  const double l[2] = {0, 2}, bt[2] = {0, 1}, r[2] = {1, 3}, t[2] = {1, 2};
  CHECK_OK(datamunge_plot_rectangles(&b, l, 2, bt, 2, r, 2, t, 2, T("boxes"), col(1, 1, 1)));
  CHECK(count(p) == 4 && layer(p, 2).label.size == 5 && layer(p, 3).label.size == 0);
  /* A misordered rectangle before a non-finite one: the coordinate error still wins. */
  const double bad_l[2] = {5, 0}, bad_t[2] = {1, INFINITY};
  CHECK_STATUS(datamunge_plot_rectangles(&b, bad_l, 2, bt, 2, r, 2, bad_t, 2, T(""), col(1, 1, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot layer: expected matching nonempty finite coordinate vectors");
  CHECK_STATUS(datamunge_plot_rectangles(&b, bad_l, 2, bt, 2, r, 2, t, 2, T(""), col(1, 1, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rectangles: lower bound exceeds upper bound");
  b.vt->reserve_series(b.self, 1000); /* a hint only */
  CHECK(count(p) == 4);
  const double qx[4] = {2, 3, 3, 2}, qy[4] = {1, 1, 2, 2};
  CHECK(same(layer(p, 3).x, qx, 4) && same(layer(p, 3).y, qy, 4));

  const double pos[2] = {0, 1}, val[2] = {-2, 3};
  CHECK_OK(datamunge_plot_horizontal_bars(&b, pos, 2, val, 2, T(""), col(1, 1, 1), 0.5));
  const double hx[4] = {-2, 0, 0, -2}, hy[4] = {-0.25, -0.25, 0.25, 0.25};
  CHECK(same(layer(p, 4).x, hx, 4) && same(layer(p, 4).y, hy, 4));
  datamunge_plot_RPlot_free(p);
}

static void test_bars(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double x[1] = {0}, r0[1] = {1}, r1[1] = {-2};
  const datamunge_cvec_f64 rows[2] = {{r0, 1, 1}, {r1, 1, 1}};
  const datamunge_text labels[2] = {{"a", 1}, {"b", 1}};
  CHECK_OK(datamunge_plot_grouped_bars(&b, x, 1, rows, 2, labels, 2, NULL, 0, 0.8));
  CHECK(count(p) == 2 && layer(p, 0).x[0] == -0.2 && layer(p, 0).bar_width == 0.4);
  CHECK_NEAR(layer(p, 1).x[0], 0.2, 1e-15);
  CHECK(layer(p, 1).color.r == 234 && layer(p, 1).label.data[0] == 'b');
  CHECK_OK(datamunge_plot_stacked_bars(&b, x, 1, rows, 2, NULL, 0, NULL, 0, 1.0));
  CHECK(count(p) == 4);
  const double s1y[4] = {-2, -2, 0, 0}; /* the negative value stacks down from zero */
  CHECK(same(layer(p, 3).y, s1y, 4));
  const double wx[2] = {0, 1}, ch[2] = {2, -1};
  CHECK_OK(datamunge_plot_waterfall(&b, wx, 2, ch, 2, 0.5, col(0, 255, 0), col(255, 0, 0)));
  const double w1y[4] = {1, 1, 2, 2};
  CHECK(count(p) == 6 && same(layer(p, 5).y, w1y, 4) && layer(p, 5).color.r == 255);
  CHECK_STATUS(datamunge_plot_grouped_bars(&b, x, 1, rows, 2, labels, 1, NULL, 0, 0.8),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bar groups: expected one label per series or no labels");
  CHECK(count(p) == 6);
  datamunge_plot_RPlot_free(p);
}

static void test_distributions(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double sample[3] = {2, 1, 2};
  CHECK_OK(datamunge_plot_ecdf(&b, sample, 3, T(""), col(0, 0, 0), 2.0));
  datamunge_plot_DataSeriesView s = layer(p, 0);
  const double ex[4] = {1, 1, 2, 2}, ey[4] = {0, 1.0 / 3.0, 1.0 / 3.0, 1};
  CHECK(s.nx == 4 && same(s.x, ex, 4) && same(s.y, ey, 4));
  CHECK_OK(datamunge_plot_dot_stack(&b, sample, 3, col(0, 0, 0), 4.0));
  const double dx[3] = {1, 2, 2}, dy[3] = {1, 1, 2};
  CHECK(same(layer(p, 1).x, dx, 3) && same(layer(p, 1).y, dy, 3));
  const double f[2] = {0, 1};
  CHECK_OK(datamunge_plot_frequency_polygon(&b, f, 2, 2, col(0, 0, 0)));
  const double fx[4] = {-0.25, 0.25, 0.75, 1.25}, fy[4] = {0, 1, 1, 0};
  CHECK(same(layer(p, 2).x, fx, 4) && same(layer(p, 2).y, fy, 4));
  const double qa[3] = {3, 1, 2}, qb[2] = {10, 0};
  CHECK_OK(datamunge_plot_qqplot(&b, qa, 3, qb, 2, col(0, 0, 0)));
  const double qx[2] = {1, 3}, qy[2] = {0, 10};
  CHECK(same(layer(p, 3).x, qx, 2) && same(layer(p, 3).y, qy, 2));
  CHECK_STATUS(datamunge_plot_qqplot(&b, qa, 3, qb, 1, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "qqplot: need at least two values per sample");

  const double a[3] = {1, 2, 3}, c[3] = {1, 2, 5};
  CHECK_OK(datamunge_plot_bland_altman(&b, a, 3, c, 3, col(0, 0, 0)));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_ablines == 3 && v.ablines[0].value == -2.0 / 3.0 && v.settings->has_y_limits);
  CHECK(v.series[4].x[2] == 4 && v.series[4].y[2] == -2);

  const double flat[4] = {1, 1, 1, 1};
  CHECK_STATUS(datamunge_plot_autocorrelation(&b, flat, 4, 2, false, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acf: series is constant");
  const double ts[5] = {1, 3, 2, 5, 4};
  CHECK_OK(datamunge_plot_autocorrelation(&b, ts, 5, 2, false, col(0, 0, 0)));
  s = layer(p, 5);
  CHECK(s.nx == 6 && s.x[0] == 0 && s.y[1] == 1.0 && s.x[4] == 2);
  CHECK_OK(datamunge_plot_autocorrelation(&b, ts, 5, 2, true, col(0, 0, 0)));
  CHECK(layer(p, 6).x[0] == 1 && layer(p, 6).nx == 4);
  datamunge_plot_RPlot_free(p);
}

static void test_charts(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double counts[3] = {1, 3, 2};
  CHECK_OK(datamunge_plot_pareto(&b, counts, 3, NULL, 0, col(0, 0, 0)));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 2 && v.series[0].y[0] == 50 && v.series[1].y[2] == 100);
  CHECK(v.n_x_tick_labels == 3 && v.x_tick_labels[0].size == 1 && v.x_tick_labels[0].data[0] == '2' &&
        v.x_tick_labels[2].data[0] == '1');
  CHECK(v.y_label.size == 7 && memcmp(v.y_label.data, "Percent", 7) == 0 && v.settings->y_max == 100);
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  const double w[2] = {1, 1};
  const datamunge_text names[2] = {{"left", 4}, {"right", 5}};
  CHECK_OK(datamunge_plot_treemap(&b, w, 2, names, 2, NULL, 0));
  datamunge_plot_RPlot_view(p, &v);
  const double t0[4] = {0, 0.5, 0.5, 0}, t1[4] = {0.5, 1, 1, 0.5};
  CHECK(v.n_series == 4 && same(v.series[0].x, t0, 4) && same(v.series[1].x, t1, 4));
  CHECK(v.series[2].kind == DATAMUNGE_PLOT_KIND_TEXT && v.series[2].x[0] == 0.25 && v.settings->hide_axes);
  const double bad_w[2] = {1, 0};
  CHECK_STATUS(datamunge_plot_treemap(&b, bad_w, 2, NULL, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "treemap: expected positive weights and matching optional labels");
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  const double rv[4] = {1, 0.5, 1, 0.5};
  CHECK_OK(datamunge_plot_radar(&b, rv, 4, NULL, 0, col(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 6 && v.series[5].y[0] == 1 && v.settings->x_min == -1.32 && v.settings->hide_axes);
  const double bad_r[2] = {0.5, 0.5};
  CHECK_STATUS(datamunge_plot_radar(&b, bad_r, 2, NULL, 0, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  const double pos[3] = {0, 1, 2};
  const size_t from[1] = {0}, to[1] = {2}, bad_to[1] = {3};
  CHECK_OK(datamunge_plot_arc_diagram(&b, pos, 3, from, 1, to, 1, col(0, 0, 0)));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 2 && v.series[0].nx == 48 && v.series[0].x[47] == 2 && v.series[0].y[47] == 0);
  CHECK(fabs(v.series[0].y[23] - 1.0) < 0.02);
  CHECK_STATUS(datamunge_plot_arc_diagram(&b, pos, 3, from, 1, bad_to, 1, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arc diagram: invalid edge endpoint");
  CHECK(count(p) == 2);
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  const double r0[3] = {1, 0, 0}, r1[3] = {0, 1, 1};
  const datamunge_cvec_f64 tern[2] = {{r0, 3, 1}, {r1, 3, 1}};
  CHECK_OK(datamunge_plot_ternary(&b, tern, 2, NULL, 0, col(0, 0, 0)));
  CHECK(count(p) == 2 && layer(p, 1).x[0] == 0 && layer(p, 1).x[1] == 0.75);
  datamunge_plot_RPlot_free(p);
}

static void test_grids(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double x[2] = {0, 10}, y[2] = {0, 20}, z0[2] = {0, 0}, z1[2] = {1, 1};
  const datamunge_cvec_f64 z[2] = {{z0, 2, 1}, {z1, 2, 1}};
  CHECK_OK(datamunge_plot_contour(&b, x, 2, y, 2, z, 2, 0.5, col(0, 0, 0), 2.0));
  datamunge_plot_DataSeriesView s = layer(p, 0);
  CHECK(s.nx == 2 && s.y[0] == 10 && s.y[1] == 10);
  CHECK_STATUS(datamunge_plot_contour(&b, x, 2, y, 2, z, 1, 0.5, col(0, 0, 0), 2.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "contour: grid must have y rows of x samples");
  CHECK_OK(datamunge_plot_wireframe(&b, x, 2, y, 2, z, 2, col(0, 0, 0)));
  CHECK(layer(p, 1).nx == 8);
  const double c[2] = {0, 1};
  const datamunge_cvec_f64 rx[1] = {{c, 2, 1}};
  const double v1[1] = {1};
  CHECK_STATUS(datamunge_plot_choropleth(&b, rx, 1, rx, 1, v1, 1, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "choropleth: rings need at least three vertices");
  CHECK(count(p) == 2);
  datamunge_plot_RPlot_free(p);
}

static void test_validation(void) {
  datamunge_plot_PlotBuilder b;
  datamunge_plot_RPlot* p = fresh(&b);
  const double x[3] = {0, 1, 1}, y[3] = {1, 2, 3}, nan3[3] = {0, NAN, 1};
  CHECK_STATUS(datamunge_plot_steps(&b, x, 3, y, 3, T(""), col(0, 0, 0), 2.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot layer: expected strictly increasing coordinates");
  CHECK_STATUS(datamunge_plot_stems(&b, nan3, 3, y, 3, 0, col(0, 0, 0), 2.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot layer: expected matching nonempty finite coordinate vectors");
  CHECK_STATUS(datamunge_plot_stems(&b, y, 3, y, 3, 0, col(0, 0, 0), 0.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot layer: width must be positive and finite");
  CHECK_STATUS(datamunge_plot_stems(&b, y, 3, y, 3, INFINITY, col(0, 0, 0), 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot layer: segment coordinates overflowed");
  CHECK_STATUS(datamunge_plot_rug(&b, y, 3, 1, 1, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rug: tick endpoints must differ");
  const double neg[3] = {1, -1, 1};
  CHECK_STATUS(datamunge_plot_bubbles(&b, y, 3, y, 3, neg, 3, T(""), col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bubbles: radii must be nonnegative");
  const double one[2] = {1, 2};
  CHECK_STATUS(datamunge_plot_bland_altman(&b, one, 1, one, 1, col(0, 0, 0)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bland\xE2\x80\x93" "Altman: need at least two pairs");
  const double o[1] = {1}, h[1] = {0.5}, l[1] = {0}, c[1] = {1};
  CHECK_STATUS(datamunge_plot_candlesticks(&b, o, 1, o, 1, h, 1, l, 1, c, 1, 0.6, col(0, 0, 0), col(0, 0, 0)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "financial chart: quote lies outside its low/high or has invalid bounds");
  CHECK(count(p) == 0);
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_lines_and_segments();
  test_areas_and_rectangles();
  test_bars();
  test_distributions();
  test_charts();
  test_grids();
  test_validation();
  return check_finish();
}
