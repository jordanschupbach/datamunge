/** @file sparse_kernel_plots.c
 *  @brief Sparse kernel regression plots (C port of the C++ plot_relevance_fit()). */

#include <datamunge/stats/sparse_kernel_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>

#include "detail/model_plot_helpers.h"

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

/* First index k with v < g[k] (std::upper_bound over an increasing grid). */
static size_t upper_bound(const double* g, size_t m, double v) {
  size_t lo = 0, len = m;
  while (len > 0) {
    const size_t half = len / 2;
    if (!(v < g[lo + half]))
      lo += half + 1, len -= half + 1;
    else
      len = half;
  }
  return lo;
}

datamunge_status datamunge_stats_plot_relevance_fit(datamunge_plot_PlotBuilder* top, datamunge_plot_PlotBuilder* bottom,
                                                   const double* x, size_t n, const double* y, size_t ny,
                                                   const double* grid, size_t m, const double* mean, size_t nmean,
                                                   const double* sd, size_t nsd, const char* retained,
                                                   size_t nretained, const datamunge_stats_RelevanceFitOptions* o) {
  static const datamunge_plot_RGB band = {37, 99, 235, 0.18}, green = {22, 163, 74, 1.0}, blue = {37, 99, 235, 1.0},
                                  data = {75, 85, 99, 0.75}, red = {220, 38, 38, 1.0}, white = {255, 255, 255, 1.0},
                                  dark = {75, 85, 99, 1.0}, grey = DATAMUNGE_STATS_PLOT_GREY;
  double *buf = NULL, *lo, *hi, *rx, *ry, *rw, pad, xl, xr, xmin, xmax;
  size_t i, nr = 0, outside = 0;
  char sub[256], zt[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0 || ny != n || nretained != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: x, y and retained must match");
  if (m < 2 || nmean != m || nsd != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: mean and sd must match the grid");
  if (o->n_truth != 0 && o->n_truth != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: truth must match the grid");
  if (o->n_weights != 0 && o->n_weights != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: one weight per training point");
  for (i = 1; i < m; ++i)
    if (!(grid[i] > grid[i - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: grid must increase");
  for (i = 0; i < m; ++i)
    if (!(sd[i] >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: sd must be non-negative");
  if (o->n_weights != 0 && !bottom)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_relevance_fit: weights need a second panel");
  buf = (double*)datamunge_alloc((2 * m + 3 * n) * sizeof *buf);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_relevance_fit: out of memory");
  lo = buf, hi = lo + m, rx = hi + m, ry = rx + n, rw = ry + n;
  for (i = 0; i < m; ++i) lo[i] = mean[i] - o->z * sd[i], hi[i] = mean[i] + o->z * sd[i];
  CHECK(datamunge_plot_ribbon(top, grid, m, lo, m, hi, m, band));
  if (o->n_truth != 0) CHECK(datamunge_plot_line(top, grid, m, o->truth, m, datamunge_text_of("truth"), green, 1.6));
  CHECK(datamunge_plot_line(top, grid, m, mean, m, datamunge_text_of("predictive mean"), blue, 2.2));
  CHECK(datamunge_plot_points(top, x, n, y, n, datamunge_text_of("data"), data, 3.2));
  for (i = 0; i < n; ++i) {
    size_t k;
    double l, h;
    if (retained[i]) rx[nr] = x[i], ry[nr] = y[i], rw[nr] = o->n_weights == 0 ? 0.0 : o->weights[i], ++nr;
    /* Band at x[i] by linear interpolation on the grid (clamped at the ends). */
    k = upper_bound(grid, m, x[i]);
    if (k == 0)
      l = lo[0], h = hi[0];
    else if (k == m)
      l = lo[m - 1], h = hi[m - 1];
    else {
      const double t = (x[i] - grid[k - 1]) / (grid[k] - grid[k - 1]);
      l = lo[k - 1] + t * (lo[k] - lo[k - 1]), h = hi[k - 1] + t * (hi[k] - hi[k - 1]);
    }
    outside += y[i] < l || y[i] > h;
  }
  if (nr != 0) {
    CHECK(datamunge_plot_points(top, rx, nr, ry, nr, o->point_name, red, 7.0));
    CHECK(datamunge_plot_points(top, rx, nr, ry, nr, datamunge_text_of(""), white, 4.2));
    CHECK(datamunge_plot_points(top, rx, nr, ry, nr, datamunge_text_of(""), dark, 3.2));
  }
  /* Shared x limits so the weight stems line up with the fit above. */
  pad = 0.03 * (grid[m - 1] - grid[0]);
  xmin = x[0], xmax = x[0];
  for (i = 1; i < n; ++i) {
    if (x[i] < xmin) xmin = x[i];
    if (xmax < x[i]) xmax = x[i];
  }
  xl = (xmin < grid[0] ? xmin : grid[0]) - pad;
  xr = (grid[m - 1] < xmax ? xmax : grid[m - 1]) + pad;
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(top), xl, xr));
  CHECK(datamunge_plot_set_text(top, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Sparse kernel fit")));
  datamunge_plot_format_value(o->z, 3, zt, sizeof zt);
  datamunge_text_snprintf(sub, sizeof sub, "%zu of %zu points retained; %zu outside the \xc2\xb1%s sd band", nr, n,
                          outside, zt);
  CHECK(datamunge_plot_set_text(top, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(top, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  CHECK(datamunge_plot_set_text(top, DATAMUNGE_PLOT_Y_LABEL, o->y_label));
  if (o->n_weights == 0) goto done;
  if (nr != 0) {
    CHECK(datamunge_plot_stems(bottom, rx, nr, rw, nr, 0.0, red, 2.0));
    CHECK(datamunge_plot_points(bottom, rx, nr, rw, nr, datamunge_text_of(""), red, 5.0));
  }
  CHECK(datamunge_plot_abline(bottom, 0.0, 0.0, grey, 1.0));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(bottom), xl, xr));
  CHECK(datamunge_plot_set_text(bottom, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Weights of the retained basis functions")));
  CHECK(datamunge_plot_set_text(bottom, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  CHECK(datamunge_plot_set_text(bottom, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("weight")));
done:
  datamunge_free(buf);
  return st;
}
