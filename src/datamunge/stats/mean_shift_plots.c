/** @file mean_shift_plots.c
 *  @brief Gaussian mean-shift paths, basins and density surface (C port of
 *         mean_shift_plots.cpp).
 */
#include <datamunge/stats/mean_shift_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/mean_shift.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "mean shift plots: out of memory"); }

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status set_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                  ...) {
  datamunge_text_buffer b = {0};
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (b.failed) {
    datamunge_text_buffer_free(&b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b.data ? b.data : "", b.size));
  datamunge_text_buffer_free(&b);
  return st;
}

/** @brief Scratch of a trajectory: the current point, the next one (d each) and n log weights. */
typedef struct walk_work {
  double* cur;
  double* next;
  double* logw;
} walk_work;

static datamunge_status work_alloc(walk_work* w, size_t n, size_t d) {
  w->cur = NULL, w->next = NULL, w->logw = NULL;
  if (d > SIZE_MAX / sizeof(double) / 2 - 1 || n > SIZE_MAX / sizeof(double) - 2 * d) return no_memory();
  w->cur = (double*)datamunge_alloc((2 * d + n + 1) * sizeof(double));
  if (!w->cur) return no_memory();
  w->next = w->cur + d, w->logw = w->next + d;
  return DATAMUNGE_OK;
}

/** @brief Runs one trajectory from @p start; the end point is left in w->cur. With @p path, every
 *         point is appended there (row-major, grown as needed) and @p npts counts them. */
static datamunge_status walk(datamunge_cmat_f64 X, const double* start, double h, size_t max_iterations, double tolerance,
                             walk_work* w, double** path, size_t* cap, size_t* npts) {
  const size_t n = X.rows, d = X.cols;
  size_t it, i, j;
  for (j = 0; j < d; ++j) w->cur[j] = start[j];
  if (path) {
    *npts = 0;
    if (*cap < 1) {
      double* grown = (double*)datamunge_realloc(*path, (d ? d : 1) * sizeof(double));
      if (!grown) return no_memory();
      *path = grown, *cap = 1;
    }
    for (j = 0; j < d; ++j) (*path)[j] = w->cur[j];
    *npts = 1;
  }
  for (it = 0; it < max_iterations; ++it) {
    double top = -INFINITY, total = 0, step = 0;
    for (i = 0; i < n; ++i) {
      double s = 0;
      for (j = 0; j < d; ++j)
        s += (datamunge_cmat_f64_get(X, i, j) - w->cur[j]) * (datamunge_cmat_f64_get(X, i, j) - w->cur[j]);
      w->logw[i] = -0.5 * s / (h * h), top = top < w->logw[i] ? w->logw[i] : top;
    }
    for (j = 0; j < d; ++j) w->next[j] = 0.0;
    for (i = 0; i < n; ++i) {
      const double wt = exp(w->logw[i] - top);
      total += wt;
      for (j = 0; j < d; ++j) w->next[j] += wt * datamunge_cmat_f64_get(X, i, j);
    }
    for (j = 0; j < d; ++j) w->next[j] /= total, step += (w->next[j] - w->cur[j]) * (w->next[j] - w->cur[j]);
    for (j = 0; j < d; ++j) w->cur[j] = w->next[j];
    if (path) {
      if (*npts == *cap) {
        const size_t want = *cap * 2;
        double* grown;
        if (want > SIZE_MAX / sizeof(double) / (d ? d : 1)) return no_memory();
        grown = (double*)datamunge_realloc(*path, want * (d ? d : 1) * sizeof(double));
        if (!grown) return no_memory();
        *path = grown, *cap = want;
      }
      for (j = 0; j < d; ++j) (*path)[*npts * d + j] = w->cur[j];
      ++*npts;
    }
    if (sqrt(step) <= tolerance * h) break;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_mean_shift_path(datamunge_cmat_f64 X, const double* start, size_t n_start, double h,
                                                size_t max_iterations, double tolerance, double** out,
                                                size_t* n_points) {
  walk_work w;
  size_t cap = 0;
  datamunge_status st;
  *out = NULL, *n_points = 0;
  if (!(h > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean_shift_path: bandwidth must be positive");
  if (X.rows == 0 || n_start != X.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean_shift_path: start must have one value per column");
  DATAMUNGE_TRY(work_alloc(&w, X.rows, X.cols));
  st = walk(X, start, h, max_iterations, tolerance, &w, out, &cap, n_points);
  datamunge_free(w.cur);
  if (st != DATAMUNGE_OK) {
    datamunge_free(*out);
    *out = NULL, *n_points = 0;
  }
  return st;
}

datamunge_stats_MeanShiftPlotOptions datamunge_stats_MeanShiftPlotOptions_default(void) {
  datamunge_stats_MeanShiftPlotOptions o;
  o.resolution = 60;
  o.contour_levels = 6;
  o.max_iterations = 300;
  o.x_label = datamunge_text_of("x1");
  o.y_label = datamunge_text_of("x2");
  return o;
}

/** @brief Classifier context: the data, the fit and a trajectory workspace. */
typedef struct basin_ctx {
  datamunge_cmat_f64 X;
  double h;
  size_t max_iterations;
  const datamunge_stats_MeanShiftFit* fit;
  walk_work w;
} basin_ctx;

/** @brief Index of the mode nearest to (a, b) (first on ties). */
static size_t nearest_mode(const datamunge_stats_MeanShiftFit* fit, double a, double b) {
  size_t best = 0, k;
  double bd = INFINITY;
  for (k = 0; k < fit->mode_count; ++k) {
    const double dd = hypot(fit->modes[k * 2] - a, fit->modes[k * 2 + 1] - b);
    if (dd < bd) bd = dd, best = k;
  }
  return best;
}

/** @brief Each point climbs to a mode (as mean_shift_path() with tolerance 1e-8); its class is
 *         the fitted mode nearest to where it ends. */
static datamunge_status basin_classify(void* user, const double* x, size_t n, double y, size_t* out_classes,
                                       size_t* done) {
  basin_ctx* c = (basin_ctx*)user;
  size_t i;
  *done = 0;
  for (i = 0; i < n; ++i) {
    const double start[2] = {x[i], y};
    DATAMUNGE_TRY(walk(c->X, start, c->h, c->max_iterations, 1e-8, &c->w, NULL, NULL, NULL));
    out_classes[i] = nearest_mode(c->fit, c->w.cur[0], c->w.cur[1]);
    *done = i + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_mean_shift(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 X, double h,
                                                const datamunge_stats_MeanShiftPlotOptions* options) {
  static const datamunge_plot_RGB contour_color = {71, 85, 105, 0.7}, path_color = {30, 41, 59, 0.35},
                                  ink = {17, 24, 39, 1.0};
  const datamunge_stats_MeanShiftPlotOptions o = options ? *options : datamunge_stats_MeanShiftPlotOptions_default();
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  datamunge_stats_MeanShiftOptions mo;
  datamunge_stats_MeanShiftFit fit;
  basin_ctx ctx;
  size_t n, K, i, k, l, r, c, g, res, longest = 0, *held = NULL, cap = 0, npts = 0;
  double x0, x1, y0, y1, zmax = 0, *gx = NULL, *gy, *z = NULL, *path = NULL, *px = NULL, *py, *mx = NULL, *my;
  datamunge_cvec_f64* zrows = NULL;
  datamunge_plot_RGB* fills = NULL;
  datamunge_text_buffer sizes = {0};
  char hv[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  memset(&fit, 0, sizeof fit);
  ctx.w.cur = NULL;
  if (X.cols != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mean_shift: data must have two columns");
  mo.max_iterations = o.max_iterations, mo.tolerance = 1e-8, mo.merge_tolerance = 1e-3;
  DATAMUNGE_TRY(datamunge_stats_fit_mean_shift(X, h, &mo, &fit));
  n = X.rows, K = fit.mode_count;
  x0 = x1 = datamunge_cmat_f64_get(X, 0, 0), y0 = y1 = datamunge_cmat_f64_get(X, 0, 1);
  for (i = 0; i < n; ++i) {
    const double a = datamunge_cmat_f64_get(X, i, 0), b = datamunge_cmat_f64_get(X, i, 1);
    x0 = a < x0 ? a : x0, x1 = x1 < a ? a : x1, y0 = b < y0 ? b : y0, y1 = y1 < b ? b : y1;
  }
  x0 -= h, x1 += h, y0 -= h, y1 += h;
  res = o.resolution < 2 ? 2 : o.resolution;
  g = res + 1;
  if (g > SIZE_MAX / sizeof(double) / g || K > SIZE_MAX / sizeof(double) / 2 || n > SIZE_MAX / sizeof(double) / 2) {
    st = no_memory();
    goto done;
  }
  fills = (datamunge_plot_RGB*)datamunge_alloc((K + 1) * sizeof(datamunge_plot_RGB));
  held = (size_t*)datamunge_alloc((K + 1) * sizeof(size_t));
  mx = (double*)datamunge_alloc((2 * K + 1) * sizeof(double));
  px = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  gx = (double*)datamunge_alloc(2 * g * sizeof(double));
  z = (double*)datamunge_alloc(g * g * sizeof(double));
  zrows = (datamunge_cvec_f64*)datamunge_alloc(g * sizeof(datamunge_cvec_f64));
  if (!fills || !held || !mx || !px || !gx || !z || !zrows) {
    st = no_memory();
    goto done;
  }
  my = mx + K, py = px + n, gy = gx + g;
  TRY_GOTO(work_alloc(&ctx.w, n, 2));
  for (k = 0; k < K; ++k) fills[k] = datamunge_plot_tint(pal[k % np], 0.85);
  ctx.X = X, ctx.h = h, ctx.max_iterations = o.max_iterations, ctx.fit = &fit;
  TRY_GOTO(datamunge_plot_add_class_regions(p, basin_classify, &ctx, x0, x1, y0, y1, res, fills, K));
  /* Kernel density on the grid (unnormalised: contour levels are relative). */
  for (i = 0; i < g; ++i)
    gx[i] = x0 + (x1 - x0) * (double)i / (double)(g - 1), gy[i] = y0 + (y1 - y0) * (double)i / (double)(g - 1);
  for (r = 0; r < g; ++r) {
    for (c = 0; c < g; ++c) {
      double s = 0;
      for (i = 0; i < n; ++i)
        s += exp(-0.5 * (pow(datamunge_cmat_f64_get(X, i, 0) - gx[c], 2) + pow(datamunge_cmat_f64_get(X, i, 1) - gy[r], 2)) /
                 (h * h));
      z[r * g + c] = s, zmax = zmax < s ? s : zmax;
    }
    zrows[r] = datamunge_cvec_f64_of(z + r * g, g);
  }
  for (l = 1; l <= o.contour_levels; ++l)
    TRY_GOTO(datamunge_plot_contour(p, gx, g, gy, g, zrows, g, zmax * (double)l / (double)(o.contour_levels + 1),
                                    contour_color, 0.9));
  for (i = 0; i < n; ++i) {
    const double start[2] = {datamunge_cmat_f64_get(X, i, 0), datamunge_cmat_f64_get(X, i, 1)};
    size_t q;
    double *lx, *ly;
    TRY_GOTO(walk(X, start, h, o.max_iterations, 1e-8, &ctx.w, &path, &cap, &npts));
    longest = longest < npts - 1 ? npts - 1 : longest;
    /* Split the interleaved points into x and y (path has room for 2 * cap values). */
    lx = (double*)datamunge_alloc(2 * npts * sizeof(double));
    if (!lx) {
      st = no_memory();
      goto done;
    }
    ly = lx + npts;
    for (q = 0; q < npts; ++q) lx[q] = path[2 * q], ly[q] = path[2 * q + 1];
    st = datamunge_plot_line(p, lx, npts, ly, npts, datamunge_text_of(""), path_color, 0.8);
    datamunge_free(lx);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (k = 0; k < K; ++k) held[k] = 0;
  for (i = 0; i < n; ++i) ++held[fit.labels[i]];
  for (k = 0; k < K; ++k) {
    size_t m = 0;
    datamunge_text_buffer label = {0};
    for (i = 0; i < n; ++i)
      if (fit.labels[i] == k) px[m] = datamunge_cmat_f64_get(X, i, 0), py[m] = datamunge_cmat_f64_get(X, i, 1), ++m;
    datamunge_text_appendf(&label, "mode %zu basin (%zu)", k + 1, held[k]);
    if (label.failed) {
      datamunge_text_buffer_free(&label);
      st = no_memory();
      goto done;
    }
    st = datamunge_plot_points(p, px, m, py, m, datamunge_text_n(label.data, label.size), pal[k % np], 3.5);
    datamunge_text_buffer_free(&label);
    if (st != DATAMUNGE_OK) goto done;
    datamunge_text_appendf(&sizes, "%s%zu", sizes.size ? ", " : "", held[k]);
  }
  for (k = 0; k < K; ++k) mx[k] = fit.modes[k * 2], my[k] = fit.modes[k * 2 + 1];
  TRY_GOTO(datamunge_plot_points(p, mx, K, my, K, datamunge_text_of("modes"), ink, 9.0));
  if (sizes.failed) {
    st = no_memory();
    goto done;
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), x0, x1));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), y0, y1));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Mean shift")));
  datamunge_plot_format_value(h, 3, hv, sizeof hv);
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE,
                     "bandwidth %s: %zu mode%s holding %s observations; paths take up to %zu steps", hv, K,
                     K == 1 ? "" : "s", sizes.data ? sizes.data : "", longest));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o.x_label));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o.y_label));
done:
  datamunge_text_buffer_free(&sizes);
  datamunge_stats_MeanShiftFit_free(&fit);
  datamunge_free(ctx.w.cur);
  datamunge_free(fills);
  datamunge_free(held);
  datamunge_free(mx);
  datamunge_free(px);
  datamunge_free(gx);
  datamunge_free(z);
  datamunge_free(zrows);
  datamunge_free(path);
  return st;
}
