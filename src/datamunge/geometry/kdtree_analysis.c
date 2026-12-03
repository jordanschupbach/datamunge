/** @file kdtree_analysis.c
 *  @brief KD demo cloud and nearest-query visit plot (see kdtree_analysis.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/kdtree_analysis.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

datamunge_status datamunge_geometry_kd_demo_points(size_t n, uint32_t seed, size_t max_points,
                                                   datamunge_geometry_Point2D** out) {
  *out = NULL;
  if ((max_points && n > max_points) || n > (size_t)PTRDIFF_MAX / sizeof(datamunge_geometry_Point2D))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KD complete fixture ceiling");
  if (n == 0) return DATAMUNGE_OK;
  datamunge_geometry_Point2D* pts = (datamunge_geometry_Point2D*)datamunge_alloc(n * sizeof *pts);
  if (!pts) return datamunge_error(DATAMUNGE_NO_MEMORY, "KD demo points");
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&engine);
  for (size_t i = 0; i < n; ++i) {
    /* Finite bounds and an infallible engine: these draws cannot fail. */
    (void)datamunge_random_uniform(&source, 0, 20, &pts[i].x);
    (void)datamunge_random_uniform(&source, 0, 20, &pts[i].y);
  }
  *out = pts;
  return DATAMUNGE_OK;
}

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double kd_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Opaque RGB colour. */
static datamunge_plot_RGB kd_rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_geometry_kd_trace_plot(datamunge_plot_PlotBuilder* p,
                                                  const datamunge_geometry_KDNearestTrace* t, size_t max_points) {
  const size_t n = t->point_count;
  if (max_points && n > max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KD complete display ceiling");
  if (n == 0 || t->original_index >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD display result");
  double lo_x = t->query.x, hi_x = lo_x, lo_y = t->query.y, hi_y = lo_y;
  if (!isfinite(lo_x) || !isfinite(lo_y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD display query");
  size_t visits = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_geometry_Point2D q = t->points[i];
    if (!isfinite(q.x) || !isfinite(q.y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD display finite points");
    lo_x = q.x < lo_x ? q.x : lo_x;
    hi_x = hi_x < q.x ? q.x : hi_x;
    lo_y = q.y < lo_y ? q.y : lo_y;
    hi_y = hi_y < q.y ? q.y : hi_y;
  }
  for (size_t i = 0; i < t->probe_count; ++i) {
    if (t->probes[i].original_index >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD display probe identity");
    if (t->probes[i].action == DATAMUNGE_GEOMETRY_KD_PROBE_VISIT) ++visits;
  }
  const double cx = kd_midpoint(lo_x, hi_x), cy = kd_midpoint(lo_y, hi_y);
  const long double sx = (long double)hi_x - lo_x, sy = (long double)hi_y - lo_y;
  const long double span = sx < sy ? sy : sx, wide = span > 0 ? .65L * span : 1;
  if (!isfinite(wide) || wide > DBL_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD display span");
  const double half = (double)wide;
  if (!isfinite(cx - half) || !isfinite(cx + half) || !isfinite(cy - half) || !isfinite(cy + half) ||
      cx - half >= cx + half || cy - half >= cy + half)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KD padded display span");

  double* buf = (double*)datamunge_alloc((2 * n + 2 * visits + 1) * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "KD trace plot");
  double *x = buf, *y = x + n, *vx = y + n, *vy = vx + visits;
  for (size_t i = 0; i < n; ++i) {
    x[i] = t->points[i].x;
    y[i] = t->points[i].y;
  }
  for (size_t i = 0, k = 0; i < t->probe_count; ++i)
    if (t->probes[i].action == DATAMUNGE_GEOMETRY_KD_PROBE_VISIT) {
      vx[k] = t->points[t->probes[i].original_index].x;
      vy[k++] = t->points[t->probes[i].original_index].y;
    }
  const datamunge_geometry_Point2D selected = t->points[t->original_index];
  datamunge_status s = datamunge_plot_points(p, x, n, y, n, datamunge_text_of("stored"), kd_rgb(160, 160, 160), 3);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_points(p, vx, visits, vy, visits, datamunge_text_of("visited"), kd_rgb(37, 99, 235), 5);
  datamunge_free(buf);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_points(p, &selected.x, 1, &selected.y, 1, datamunge_text_of("nearest"),
                                      kd_rgb(5, 150, 105), 8));
  DATAMUNGE_TRY(datamunge_plot_points(p, &t->query.x, 1, &t->query.y, 1, datamunge_text_of("query"),
                                      kd_rgb(220, 38, 38), 6));
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  datamunge_plot_PlotSettings_set_size(st, 850, 850);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(st, 95, 35, 60, 70));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, cx - half, cx + half));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(st, cy - half, cy + half));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                 datamunge_text_of("Actual nearest-query visits on equal coordinates"));
}
