/** @file graham_analysis.c
 *  @brief Graham demo cloud and equal-scale hull plot (see graham_analysis.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/graham_analysis.h>

#include <math.h>

static const datamunge_geometry_Point2D kDemo[DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS] = {
    {0, 0},  {10, 0}, {18, 4}, {20, 12}, {15, 20}, {6, 22}, {-2, 15}, {-4, 6}, {5, 5},  {10, 10},
    {8, 15}, {3, 10}, {12, 6}, {14, 14}, {2, 18},  {16, 10}, {7, 3},  {11, 17}, {9, 8}, {13, 11}};

void datamunge_geometry_graham_demo_points(datamunge_geometry_Point2D* out) {
  for (size_t i = 0; i < DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS; ++i) out[i] = kDemo[i];
}

/** @brief Opaque RGB colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_geometry_graham_hull_plot(datamunge_plot_PlotBuilder* p,
                                                     const datamunge_geometry_Point2D* points, size_t n,
                                                     const datamunge_geometry_Point2D* hull, size_t nhull) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Graham plot needs points");
  double xmin = points[0].x, xmax = xmin, ymin = points[0].y, ymax = ymin;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_geometry_Point2D q = points[i];
    if (!isfinite(q.x) || !isfinite(q.y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Graham plot needs finite points");
    xmin = q.x < xmin ? q.x : xmin;
    xmax = xmax < q.x ? q.x : xmax;
    ymin = q.y < ymin ? q.y : ymin;
    ymax = ymax < q.y ? q.y : ymax;
  }
  for (size_t i = 0; i < nhull; ++i)
    if (!isfinite(hull[i].x) || !isfinite(hull[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Graham plot needs finite hull");
  double span = xmax - xmin;
  if (span < ymax - ymin) span = ymax - ymin;
  if (span < 1.) span = 1.;
  const double cx = xmin / 2 + xmax / 2, cy = ymin / 2 + ymax / 2, half = .75 * span;
  if (!isfinite(half) || !isfinite(cx - half) || !isfinite(cx + half) || !isfinite(cy - half) ||
      !isfinite(cy + half) || cx - half == cx + half || cy - half == cy + half)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Graham plot span is not representable");

  double* buf = (double*)datamunge_alloc((2 * n + 2 * nhull + 1) * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "Graham plot");
  double *x = buf, *y = buf + n, *hx = y + n, *hy = hx + nhull;
  for (size_t i = 0; i < n; ++i) {
    x[i] = points[i].x;
    y[i] = points[i].y;
  }
  for (size_t i = 0; i < nhull; ++i) {
    hx[i] = hull[i].x;
    hy[i] = hull[i].y;
  }
  datamunge_status s = DATAMUNGE_OK;
  if (nhull >= 3)
    s = datamunge_plot_polygon(p, hx, nhull, hy, nhull, rgb(191, 219, 254), true);
  else if (nhull == 2)
    s = datamunge_plot_line(p, hx, nhull, hy, nhull, datamunge_text_of("hull segment"), rgb(37, 99, 235), 2);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_points(p, x, n, y, n, datamunge_text_of("input points"), rgb(30, 41, 59), 4);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_points(p, hx, nhull, hy, nhull, datamunge_text_of("hull vertices"), rgb(220, 38, 38), 6);
  datamunge_free(buf);
  DATAMUNGE_TRY(s);
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  datamunge_plot_PlotSettings_set_size(st, 850, 850);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(st, 95, 35, 60, 70));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, cx - half, cx + half));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(st, cy - half, cy + half));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                        datamunge_text_of("Graham scan: strict hull on equal coordinate scales")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}
