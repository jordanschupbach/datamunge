/** @file spatial_plots.c
 *  @brief Variograms, kriging maps, Moran and LISA plots, point-pattern envelopes, intensity maps,
 *         weights graphs and residual maps.
 */
#include <datamunge/stats/spatial_plots.h>

#include "detail/model_plot_helpers.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <fenv.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

static const datamunge_plot_RGB kBlue = DATAMUNGE_STATS_PLOT_BLUE;   /**< Observed curve color. */
static const datamunge_plot_RGB kPoint = DATAMUNGE_STATS_PLOT_POINT; /**< Translucent sample points. */
static const datamunge_plot_RGB kRed = DATAMUNGE_STATS_PLOT_RED;     /**< Fitted lines and one-way links. */
static const datamunge_plot_RGB kGrey = DATAMUNGE_STATS_PLOT_GREY;   /**< Reference lines and mutual links. */
static const datamunge_plot_RGB kLight = DATAMUNGE_STATS_PLOT_LIGHT; /**< Neutral map and reference marks. */
static const datamunge_plot_RGB kInk = DATAMUNGE_STATS_PLOT_INK;     /**< Dark sample marks. */

/* ------------------------------------------------------------------ helpers */

/** @brief Reports an allocation failure in a spatial plot. */
static datamunge_status sp_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "spatial plots: out of memory"); }

/** @brief Allocates a plot buffer and checks the byte count for overflow. */
static void* sp_alloc(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

/** @brief Creates an RGBA plot color. */
static datamunge_plot_RGB sp_rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

/** @brief Borrows a NUL-terminated plot label. */
static datamunge_text sp_t(const char* s) { return datamunge_text_of(s); }

/** @brief Appends locale-independent plot text using nearest rounding for numeric labels. */
static void sp_vappend(datamunge_text_buffer* text, const char* format, va_list args) {
  const int previous = fegetround();
  const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_vappendf(text, format, args);
  if (changed) (void)fesetround(previous);
}

/** @brief Appends formatted plot text without changing the caller's rounding mode. */
static void sp_append(datamunge_text_buffer* text, const char* format, ...) {
  va_list args;
  va_start(args, format);
  sp_vappend(text, format, args);
  va_end(args);
}

/** @brief Formats into a fresh string; returns NULL when out of memory. */
static char* sp_format(const char* format, ...) {
  datamunge_text_buffer b = {0};
  char* s = NULL;
  va_list args;
  va_start(args, format);
  sp_vappend(&b, format, args);
  va_end(args);
  if (datamunge_text_take(&b, &s) != DATAMUNGE_OK) return NULL;
  return s;
}

/** @brief Sets a text field from a fresh string and frees it. */
static datamunge_status sp_set(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, char* s) {
  datamunge_status st;
  if (!s) return sp_oom();
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

/** @brief Copies a NUL-terminated label into the plot. */
static datamunge_status sp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets the horizontal limits of a spatial panel. */
static datamunge_status sp_xlim(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo, hi);
}

/** @brief Sets the vertical limits of a spatial panel. */
static datamunge_status sp_ylim(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo, hi);
}

/** @brief Sets the ratio of horizontal to vertical scale on the panel. */
static datamunge_status sp_aspect(datamunge_plot_PlotBuilder* p, double a) {
  return datamunge_plot_PlotSettings_set_aspect(datamunge_plot_settings(p), a);
}

/** @brief Reads an element of a spatial coordinate or weight matrix. */
static double sp_get(datamunge_cmat_f64 m, size_t i, size_t j) { return datamunge_cmat_f64_get(m, i, j); }

/** @brief Gives the display label for a variogram model. */
static const char* sp_kind_name(int k) {
  switch (k) {
  case DATAMUNGE_STATS_VARIOGRAM_SPHERICAL: return "spherical";
  case DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL: return "exponential";
  case DATAMUNGE_STATS_VARIOGRAM_GAUSSIAN: return "Gaussian";
  case DATAMUNGE_STATS_VARIOGRAM_MATERN: return "Mat\xC3\xA9rn";
  default: return "model";
  }
}

/** @brief Requires one pair of coordinates for each value, with at least one row. */
static datamunge_status sp_check_coordinates(datamunge_cmat_f64 xy, size_t n, const char* who) {
  if (xy.cols != 2 || xy.rows != n || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need an n-by-2 coordinate matrix matching the values", who);
  return DATAMUNGE_OK;
}

/** @brief Checks that the weight matrix is square with one row per location. */
static datamunge_status sp_check_weights(datamunge_cmat_f64 w, size_t n, const char* who) {
  if (w.rows != n || w.cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: weights must be n-by-n", who);
  return DATAMUNGE_OK;
}

/** @brief Coordinate bounds widened by half a cell (or 4% for points). */
static void sp_map_bounds(datamunge_cmat_f64 xy, double cell, double b[4]) {
  double x0 = sp_get(xy, 0, 0), x1 = x0, y0 = sp_get(xy, 0, 1), y1 = y0, pad;
  size_t i;
  for (i = 0; i < xy.rows; ++i) {
    const double x = sp_get(xy, i, 0), y = sp_get(xy, i, 1);
    x0 = x < x0 ? x : x0, x1 = x1 < x ? x : x1, y0 = y < y0 ? y : y0, y1 = y1 < y ? y : y1;
  }
  if (cell > 0) {
    pad = cell / 2;
  } else {
    double m = x1 - x0;
    if (m < y1 - y0) m = y1 - y0;
    if (m < 1e-9) m = 1e-9;
    pad = 0.04 * m;
  }
  b[0] = x0 - pad, b[1] = x1 + pad, b[2] = y0 - pad, b[3] = y1 + pad;
}

/** @brief Draws each location as a filled square of side cell (or a point when cell is 0). */
static datamunge_status sp_draw_cells(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 xy,
                                      const datamunge_plot_RGB* colors, double cell) {
  size_t i;
  if (cell > 0) {
    const double h = cell / 2;
    for (i = 0; i < xy.rows; ++i) {
      const double x = sp_get(xy, i, 0), y = sp_get(xy, i, 1);
      const double px[4] = {x - h, x + h, x + h, x - h}, py[4] = {y - h, y - h, y + h, y + h};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, colors[i], true));
    }
    return DATAMUNGE_OK;
  } else {
    double* x = (double*)sp_alloc(2 * xy.rows, sizeof *x);
    datamunge_status st;
    if (!x) return sp_oom();
    for (i = 0; i < xy.rows; ++i) x[i] = sp_get(xy, i, 0), x[xy.rows + i] = sp_get(xy, i, 1);
    st = datamunge_plot_points_colored(p, x, xy.rows, x + xy.rows, xy.rows, colors, xy.rows, 7);
    datamunge_free(x);
    return st;
  }
}

/** @brief Fits an equal-scale map to its data and adds optional space on the right. */
static datamunge_status sp_finish_map(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 xy, double cell,
                                      double extra_right) {
  double b[4];
  sp_map_bounds(xy, cell, b);
  DATAMUNGE_TRY(sp_xlim(p, b[0], b[1] + extra_right * (b[1] - b[0])));
  DATAMUNGE_TRY(sp_ylim(p, b[2], b[3]));
  DATAMUNGE_TRY(sp_aspect(p, 1));
  DATAMUNGE_TRY(sp_text(p, DATAMUNGE_PLOT_X_LABEL, "x"));
  return sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "y");
}

/** @brief Standardized values and their row-standardized spatial lag (n values each). */
static datamunge_status sp_standardized_lag(const double* v, size_t n, datamunge_cmat_f64 w, double* z, double* lag) {
  double mean = 0, scale = 0, ss = 0, sd;
  size_t i, j;
  for (i = 0; i < n; ++i) {
    const double a = fabs(v[i]);
    mean += v[i], scale = scale < a ? a : scale;
  }
  mean /= (double)n;
  for (i = 0; i < n; ++i) ss += (v[i] - mean) * (v[i] - mean);
  if (!(ss > 1e-24 * scale * scale * (double)n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_moran_scatter: values are constant");
  sd = sqrt(ss / (double)n);
  for (i = 0; i < n; ++i) z[i] = (v[i] - mean) / sd, lag[i] = 0.0;
  for (i = 0; i < n; ++i) {
    double row = 0;
    for (j = 0; j < n; ++j) row += sp_get(w, i, j);
    if (!(row > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_moran_scatter: every location needs a neighbour");
    for (j = 0; j < n; ++j) lag[i] += sp_get(w, i, j) / row * z[j];
  }
  return DATAMUNGE_OK;
}

/** @brief Selects the color for a local Moran quadrant. */
static datamunge_plot_RGB sp_quadrant_color(int q) {
  switch (q) {
  case DATAMUNGE_STATS_LISA_HIGH_HIGH: return sp_rgb(215, 48, 39, 1.0);
  case DATAMUNGE_STATS_LISA_LOW_LOW: return sp_rgb(49, 54, 149, 1.0);
  case DATAMUNGE_STATS_LISA_HIGH_LOW: return sp_rgb(244, 165, 130, 1.0);
  case DATAMUNGE_STATS_LISA_LOW_HIGH: return sp_rgb(146, 197, 222, 1.0);
  default: return kLight;
  }
}

/* ------------------------------------------------------------------ variogram */

/** @brief Treats two missing azimuths as the same omnidirectional bin. */
static bool sp_same_direction(double a, double b) { return (isnan(a) && isnan(b)) || a == b; }

datamunge_status datamunge_stats_plot_variogram(datamunge_plot_PlotBuilder* p, const datamunge_stats_VariogramBin* bins,
                                               size_t n_bins, const datamunge_stats_VariogramModel* models,
                                               size_t n_models, bool show_pairs) {
  enum { K = 201 };
  double *dirs = NULL, *x = NULL, *y = NULL, h[K], g[K];
  size_t n_dirs = 0, b, d, k, m;
  bool directional;
  double hmax = 0, gmax = 0;
  datamunge_text_buffer sub = {0};
  char buf[32];
  datamunge_status st = DATAMUNGE_OK;
  if (n_bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_variogram: no bins");
  dirs = (double*)sp_alloc(n_bins, sizeof *dirs);
  x = (double*)sp_alloc(n_bins, sizeof *x);
  y = (double*)sp_alloc(n_bins, sizeof *y);
  if (!dirs || !x || !y) {
    st = sp_oom();
    goto done;
  }
  for (b = 0; b < n_bins; ++b) {
    for (d = 0; d < n_dirs; ++d)
      if (sp_same_direction(dirs[d], bins[b].direction)) break;
    if (d == n_dirs) dirs[n_dirs++] = bins[b].direction;
  }
  if (!(n_models == 0 || n_models == 1 || n_models == n_dirs)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_variogram: give no model, one model, or one per direction");
    goto done;
  }
  directional = !(n_dirs == 1 && isnan(dirs[0]));
  for (b = 0; b < n_bins; ++b) {
    if (hmax < bins[b].distance) hmax = bins[b].distance;
    if (hmax < bins[b].upper) hmax = bins[b].upper;
    if (gmax < bins[b].gamma) gmax = bins[b].gamma;
  }
  for (d = 0; d < n_dirs; ++d) {
    const datamunge_plot_RGB c = directional ? datamunge_plot_class_color(d) : kBlue;
    size_t np = 0;
    char* label;
    for (b = 0; b < n_bins; ++b)
      if (sp_same_direction(dirs[d], bins[b].direction) && bins[b].pairs > 0 && isfinite(bins[b].gamma))
        x[np] = bins[b].distance, y[np] = bins[b].gamma, ++np;
    label = directional ? sp_format("azimuth %g\xC2\xB0", dirs[d]) : sp_format("empirical");
    if (!label) {
      st = sp_oom();
      goto done;
    }
    st = datamunge_plot_points(p, x, np, y, np, datamunge_text_of(label), c, 5);
    datamunge_free(label);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (m = 0; m < n_models; ++m) {
    const datamunge_stats_VariogramModel* mod = &models[m];
    const datamunge_plot_RGB c = n_models == 1 ? kInk : datamunge_plot_class_color(m);
    char* label;
    if (n_models == 1) {
      if ((st = datamunge_plot_abline(p, mod->nugget + mod->partial_sill, 0, kLight, 1.0)) != DATAMUNGE_OK) goto done;
    }
    for (k = 0; k < K; ++k) {
      const double v = hmax * (double)k / 200.0, floor_h = 1e-12 * hmax;
      h[k] = v;
      if ((st = datamunge_stats_variogram_model_value(mod, v < floor_h ? floor_h : v, &g[k])) != DATAMUNGE_OK) goto done;
      gmax = gmax < g[k] ? g[k] : gmax;
    }
    label = n_models == 1 ? sp_format("model") : sp_format("%s range %.3g", sp_kind_name(mod->kind), mod->range);
    if (!label) {
      st = sp_oom();
      goto done;
    }
    st = datamunge_plot_line(p, h, K, g, K, datamunge_text_of(label), c, 1.6);
    datamunge_free(label);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (n_models == 1)
    sp_append(&sub, "%s: nugget %.3g, partial sill %.3g, range %.3g; grey: sill", sp_kind_name(models[0].kind),
              models[0].nugget, models[0].partial_sill, models[0].range);
  else if (n_models > 0)
    datamunge_text_appendf(&sub, "lines: fitted model per direction");
  if (show_pairs) {
    for (b = 0; b < n_bins; ++b)
      if (bins[b].pairs > 0 && isfinite(bins[b].gamma)) {
        datamunge_text_snprintf(buf, sizeof buf, "%zu", bins[b].pairs);
        if ((st = datamunge_plot_text(p, bins[b].distance, bins[b].gamma + 0.05 * gmax, sp_t(buf), kGrey, 9, 0.5)) !=
            DATAMUNGE_OK)
          goto done;
      }
    datamunge_text_appendf(&sub, "%s", sub.size == 0 ? "labels: pairs per bin" : "; labels: pairs per bin");
  }
  {
    const double rows = (double)(n_dirs + n_models);
    char* s = NULL;
    if ((st = sp_text(p, DATAMUNGE_PLOT_TITLE, directional ? "Directional variograms" : "Variogram")) != DATAMUNGE_OK)
      goto done;
    if ((st = datamunge_text_take(&sub, &s)) != DATAMUNGE_OK) goto done;
    if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE, s ? s : sp_format(""))) != DATAMUNGE_OK) goto done;
    if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "Lag distance")) != DATAMUNGE_OK) goto done;
    if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Semivariance")) != DATAMUNGE_OK) goto done;
    if ((st = sp_xlim(p, 0, hmax * 1.03)) != DATAMUNGE_OK) goto done;
    st = sp_ylim(p, 0, gmax * (1.12 + 0.08 * rows));
  }
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(dirs);
  datamunge_free(x);
  datamunge_free(y);
  return st;
}

/* ------------------------------------------------------------------ kriging */

/** @brief One kriging panel: filled contours of z (nx x ny, x-major) with the samples. */
static datamunge_status sp_kriging_panel(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                         size_t ny, const double* z, const char* title, char* sub, const char* bar,
                                         const datamunge_plot_RGB* palette, size_t n_palette, const double* sx,
                                         const double* sy, size_t n) {
  datamunge_plot_FilledContourOptions o = datamunge_plot_FilledContourOptions_default();
  datamunge_plot_RGB* viridis = NULL;
  datamunge_cvec_f64* rows = NULL;
  double lo = INFINITY, hi = -INFINITY;
  size_t i;
  datamunge_status st = DATAMUNGE_OK;
  if (!sub) return sp_oom();
  for (i = 0; i < nx * ny; ++i)
    if (isfinite(z[i])) lo = z[i] < lo ? z[i] : lo, hi = hi < z[i] ? z[i] : hi;
  if (!(hi > lo)) hi = lo + 1;
  if ((st = datamunge_plot_ColorScale_sequential(lo, hi, NULL, 0, &o.scale)) != DATAMUNGE_OK) goto done;
  if (n_palette == 0) {
    viridis = (datamunge_plot_RGB*)sp_alloc(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, sizeof *viridis);
    if (!viridis) {
      st = sp_oom();
      goto done;
    }
    if ((st = datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, viridis)) != DATAMUNGE_OK) goto done;
    palette = viridis, n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  }
  o.scale.palette = palette, o.scale.n_palette = n_palette, o.has_scale = true;
  o.color_bar = true, o.color_bar_label = sp_t(bar);
  rows = (datamunge_cvec_f64*)sp_alloc(nx, sizeof *rows);
  if (!rows) {
    st = sp_oom();
    goto done;
  }
  for (i = 0; i < nx; ++i) rows[i] = datamunge_cvec_f64_of(z + i * ny, ny);
  if ((st = datamunge_plot_add_filled_contours(p, x, nx, y, ny, rows, nx, &o)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(p, sx, n, sy, n, sp_t(""), kInk, 3.5)) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, sp_t(sub))) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "x")) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "y")) != DATAMUNGE_OK) goto done;
  st = sp_aspect(p, 1);
done:
  datamunge_free(sub);
  datamunge_free(viridis);
  datamunge_free(rows);
  return st;
}

datamunge_status datamunge_stats_plot_kriging(datamunge_plot_PlotBuilder* left, datamunge_plot_PlotBuilder* right,
                                             datamunge_cmat_f64 coordinates, const double* values, size_t n,
                                             const double* x, size_t nx, const double* y, size_t ny,
                                             const double* prediction, size_t n_prediction, const double* variance,
                                             size_t n_variance) {
  static const datamunge_plot_RGB se_palette[4] = {
      {255, 247, 236, 1.0}, {253, 187, 132, 1.0}, {239, 101, 72, 1.0}, {153, 0, 0, 1.0}};
  double *se = NULL, *sx = NULL, se_max = 0;
  size_t i;
  datamunge_status st;
  (void)values;
  DATAMUNGE_TRY(sp_check_coordinates(coordinates, n, "plot_kriging"));
  if (nx < 2 || ny < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_kriging: need at least two grid points per side");
  if (nx > SIZE_MAX / ny || n_prediction != nx * ny || n_variance != nx * ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_kriging: the result must hold one prediction per grid point");
  se = (double*)sp_alloc(nx * ny, sizeof *se);
  sx = (double*)sp_alloc(2 * n, sizeof *sx);
  if (!se || !sx) {
    st = sp_oom();
    goto done;
  }
  for (i = 0; i < nx * ny; ++i) {
    se[i] = sqrt(variance[i] < 0.0 ? 0.0 : variance[i]);
    if (isfinite(se[i])) se_max = se_max < se[i] ? se[i] : se_max;
  }
  for (i = 0; i < n; ++i) sx[i] = sp_get(coordinates, i, 0), sx[n + i] = sp_get(coordinates, i, 1);
  if ((st = sp_kriging_panel(left, x, nx, y, ny, prediction, "Kriging prediction", sp_format("%zu samples (dots)", n),
                             "prediction", NULL, 0, sx, sx + n, n)) != DATAMUNGE_OK)
    goto done;
  st = sp_kriging_panel(right, x, nx, y, ny, se, "Kriging standard error",
                        sp_format("largest %.3g, far from the samples", se_max), "SE", se_palette, 4, sx, sx + n, n);
done:
  datamunge_free(se);
  datamunge_free(sx);
  return st;
}

/* ------------------------------------------------------------------ Moran and LISA */

datamunge_status datamunge_stats_plot_moran_scatter(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                                   datamunge_cmat_f64 weights, datamunge_text title) {
  double *z = NULL, *lag, zz = 0, zl = 0, slope, lim = 0;
  size_t i;
  datamunge_status st;
  DATAMUNGE_TRY(sp_check_weights(weights, n, "plot_moran_scatter"));
  z = (double*)sp_alloc(2 * n, sizeof *z);
  if (!z) return sp_oom();
  lag = z + n;
  if ((st = sp_standardized_lag(values, n, weights, z, lag)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) zz += z[i] * z[i], zl += z[i] * lag[i];
  slope = zl / zz;
  for (i = 0; i < n; ++i) {
    const double a = fabs(z[i]), b = fabs(lag[i]);
    if (lim < a) lim = a;
    if (lim < b) lim = b;
  }
  lim *= 1.08;
  if ((st = datamunge_plot_abline(p, 0, 0, kLight, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline_v(p, 0, kLight, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(p, z, n, lag, n, sp_t(""), kPoint, 4)) != DATAMUNGE_OK) goto done;
  {
    const double lx[2] = {-lim, lim}, ly[2] = {-slope * lim, slope * lim};
    if ((st = datamunge_plot_line(p, lx, 2, ly, 2, sp_t(""), kRed, 1.5)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                   sp_format("slope = Moran's I = %.3f (row-standardized weights)", slope))) != DATAMUNGE_OK)
    goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "Standardized value")) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Spatial lag")) != DATAMUNGE_OK) goto done;
  if ((st = sp_xlim(p, -lim, lim)) != DATAMUNGE_OK) goto done;
  st = sp_ylim(p, -lim, lim);
done:
  datamunge_free(z);
  return st;
}

datamunge_status datamunge_stats_plot_lisa(datamunge_plot_PlotBuilder* scatter, datamunge_plot_PlotBuilder* map,
                                          datamunge_cmat_f64 coordinates, const double* values, size_t n,
                                          datamunge_cmat_f64 weights,
                                          const datamunge_stats_LocalStatisticOptions* options, double alpha,
                                          double cell_size) {
  static const char* const names[4] = {"high-high", "low-low", "high-low", "low-high"};
  static const int order[4] = {DATAMUNGE_STATS_LISA_HIGH_HIGH, DATAMUNGE_STATS_LISA_LOW_LOW,
                               DATAMUNGE_STATS_LISA_HIGH_LOW, DATAMUNGE_STATS_LISA_LOW_HIGH};
  const datamunge_plot_RGB none = {229, 231, 235, 1.0};
  datamunge_stats_LocalStatistic* local = NULL;
  datamunge_plot_RGB* colors = NULL;
  double* z = NULL;
  size_t counts[4] = {0, 0, 0, 0}, i;
  const bool permuted = options->permutations > 0;
  datamunge_status st;
  DATAMUNGE_TRY(sp_check_coordinates(coordinates, n, "plot_lisa"));
  if (!(alpha > 0 && alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_lisa: alpha must lie in (0, 1)");
  if (cell_size < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_lisa: negative cell size");
  DATAMUNGE_TRY(datamunge_stats_local_morans_i(values, n, weights, options, &local));
  colors = (datamunge_plot_RGB*)sp_alloc(n, sizeof *colors);
  z = (double*)sp_alloc(2 * n, sizeof *z);
  if (!colors || !z) {
    st = sp_oom();
    goto done;
  }
  for (i = 0; i < n; ++i) {
    const double pv = permuted ? local[i].permutation_p_value : local[i].p_value;
    const bool sig = pv < alpha;
    colors[i] = sig ? sp_quadrant_color((int)local[i].quadrant) : none;
    if (sig && (int)local[i].quadrant >= 0 && (int)local[i].quadrant < 4) ++counts[local[i].quadrant];
  }
  if ((st = datamunge_stats_plot_moran_scatter(scatter, values, n, weights, sp_t("Moran scatterplot"))) != DATAMUNGE_OK)
    goto done;
  if ((st = sp_standardized_lag(values, n, weights, z, z + n)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points_colored(scatter, z, n, z + n, n, colors, n, 4.5)) != DATAMUNGE_OK) goto done;
  if ((st = sp_draw_cells(map, coordinates, colors, cell_size)) != DATAMUNGE_OK) goto done;
  {
    const double cx = sp_get(coordinates, 0, 0), cy = sp_get(coordinates, 0, 1);
    for (i = 0; i < 4; ++i) {
      char* label = sp_format("%s (%zu)", names[i], counts[order[i]]);
      if (!label) {
        st = sp_oom();
        goto done;
      }
      st = datamunge_plot_points(map, &cx, 1, &cy, 1, sp_t(label), sp_quadrant_color(order[i]), 0.01);
      datamunge_free(label);
      if (st != DATAMUNGE_OK) goto done;
    }
    if ((st = datamunge_plot_points(map, &cx, 1, &cy, 1, sp_t("not significant"), none, 0.01)) != DATAMUNGE_OK) goto done;
  }
  if ((st = sp_text(map, DATAMUNGE_PLOT_TITLE, "LISA cluster map")) != DATAMUNGE_OK) goto done;
  if ((st = sp_set(map, DATAMUNGE_PLOT_SUBTITLE,
                   sp_format("local Moran p < %g (%s), unadjusted", alpha, permuted ? "permutation" : "normal"))) !=
      DATAMUNGE_OK)
    goto done;
  st = sp_finish_map(map, coordinates, cell_size, 0.45);
done:
  datamunge_free(local);
  datamunge_free(colors);
  datamunge_free(z);
  return st;
}

/* ------------------------------------------------------------------ point patterns */

datamunge_status datamunge_stats_plot_point_pattern_functions(datamunge_plot_PlotBuilder* pk,
                                                             datamunge_plot_PlotBuilder* pl,
                                                             datamunge_plot_PlotBuilder* pg,
                                                             datamunge_plot_PlotBuilder* pf, datamunge_cmat_f64 points,
                                                             const datamunge_stats_RectangleWindow* window,
                                                             const double* r, size_t nr, size_t simulations,
                                                             uint64_t seed) {
  static const struct {
    datamunge_stats_PointPatternSummary kind;
    const char* title;
    const char* ylabel;
    bool centre;
  } specs[4] = {{DATAMUNGE_STATS_POINT_SUMMARY_K, "Ripley's K", "K(r)", false},
                {DATAMUNGE_STATS_POINT_SUMMARY_L, "Besag's L, centred", "L(r) \xE2\x88\x92 r", true},
                {DATAMUNGE_STATS_POINT_SUMMARY_G, "Nearest-neighbour G", "G(r)", false},
                {DATAMUNGE_STATS_POINT_SUMMARY_F, "Empty-space F", "F(r)", false}};
  datamunge_plot_PlotBuilder* panels[4];
  double *buf = NULL, *obs, *th, *lo, *up, *px, *py, *rx, *ob2, *th2;
  datamunge_plot_RGB shade = kGrey;
  uint64_t s = seed;
  size_t q, k;
  datamunge_status st = DATAMUNGE_OK;
  panels[0] = pk, panels[1] = pl, panels[2] = pg, panels[3] = pf;
  shade.alpha = 0.25;
  if (nr > SIZE_MAX / 11) return sp_oom();
  buf = (double*)sp_alloc(11 * nr, sizeof *buf);
  if (!buf) return sp_oom();
  obs = buf, th = obs + nr, lo = th + nr, up = lo + nr, px = up + nr, py = px + 2 * nr, rx = py + 2 * nr, ob2 = rx + nr,
  th2 = ob2 + nr;
  for (q = 0; q < 4; ++q) {
    datamunge_plot_PlotBuilder* p = panels[q];
    const bool first = specs[q].kind == DATAMUNGE_STATS_POINT_SUMMARY_K;
    size_t np = 0, nk = 0, above = 0, below = 0;
    if ((st = datamunge_stats_csr_envelope(points, window, r, nr, specs[q].kind, simulations, s++,
                                           DATAMUNGE_STATS_EDGE_ISOTROPIC, obs, th, lo, up)) != DATAMUNGE_OK)
      goto done;
    if (specs[q].centre)
      for (k = 0; k < nr; ++k) obs[k] -= r[k], th[k] -= r[k], lo[k] -= r[k], up[k] -= r[k];
    for (k = 0; k < nr; ++k)
      if (isfinite(lo[k]) && isfinite(obs[k])) {
        px[np] = r[k], py[np] = lo[k], ++np;
        rx[nk] = r[k], ob2[nk] = obs[k], th2[nk] = th[k], ++nk;
        above += obs[k] > up[k], below += obs[k] < lo[k];
      }
    for (k = nr; k-- > 0;)
      if (isfinite(up[k]) && isfinite(obs[k])) px[np] = r[k], py[np] = up[k], ++np;
    if ((st = datamunge_plot_polygon(p, px, np, py, np, shade, true)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_line(p, rx, nk, th2, nk, sp_t(first ? "CSR" : ""), kRed, 1.3)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_line(p, rx, nk, ob2, nk, sp_t(first ? "observed" : ""), kBlue, 1.8)) != DATAMUNGE_OK)
      goto done;
    if ((st = sp_text(p, DATAMUNGE_PLOT_TITLE, specs[q].title)) != DATAMUNGE_OK) goto done;
    if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                     sp_format("above envelope at %zu, below at %zu of %zu distances", above, below, nk))) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "r")) != DATAMUNGE_OK) goto done;
    if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, specs[q].ylabel)) != DATAMUNGE_OK) goto done;
    if (first) {
      double top = 0;
      for (k = 0; k < np; ++k) top = top < py[k] ? py[k] : top;
      for (k = 0; k < nk; ++k) top = top < ob2[k] ? ob2[k] : top;
      if ((st = sp_ylim(p, 0, top * 1.25)) != DATAMUNGE_OK) goto done;
      if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                       sp_format("grey: %zu CSR simulations; above at %zu, below at %zu of %zu r", simulations, above,
                                 below, nk))) != DATAMUNGE_OK)
        goto done;
    }
  }
done:
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_plot_intensity(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 points,
                                               const datamunge_stats_RectangleWindow* w,
                                               const datamunge_stats_KernelIntensityOptions* options, size_t grid) {
  const datamunge_plot_RGB white = {255, 255, 255, 0.9};
  double *x = NULL, *z = NULL, *pxy = NULL, dx, dy, integral = 0, sigma;
  datamunge_cvec_f64* rows = NULL;
  datamunge_plot_FilledContourOptions o = datamunge_plot_FilledContourOptions_default();
  const size_t n = points.rows;
  size_t i;
  datamunge_status st;
  if (grid < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_intensity: grid must be at least 2");
  dx = (w->xmax - w->xmin) / (double)grid;
  dy = (w->ymax - w->ymin) / (double)grid;
  if (grid > SIZE_MAX / grid) return sp_oom();
  x = (double*)sp_alloc(2 * grid, sizeof *x);
  z = (double*)sp_alloc(grid * grid, sizeof *z);
  rows = (datamunge_cvec_f64*)sp_alloc(grid, sizeof *rows);
  pxy = (double*)sp_alloc(2 * n, sizeof *pxy);
  if (!x || !z || !rows || !pxy) {
    st = sp_oom();
    goto done;
  }
  for (i = 0; i < grid; ++i)
    x[i] = w->xmin + ((double)i + 0.5) * dx, x[grid + i] = w->ymin + ((double)i + 0.5) * dy;
  if ((st = datamunge_stats_kernel_intensity(points, w, x, grid, x + grid, grid, options, z)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < grid * grid; ++i) integral += z[i] * dx * dy;
  if (isnan(options->bandwidth)) {
    const double a = w->xmax - w->xmin, b = w->ymax - w->ymin;
    sigma = (b < a ? b : a) / 8;
  } else {
    sigma = options->bandwidth;
  }
  o.color_bar = true, o.color_bar_label = sp_t("intensity");
  for (i = 0; i < grid; ++i) rows[i] = datamunge_cvec_f64_of(z + i * grid, grid);
  if ((st = datamunge_plot_add_filled_contours(p, x, grid, x + grid, grid, rows, grid, &o)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) pxy[i] = sp_get(points, i, 0), pxy[n + i] = sp_get(points, i, 1);
  if ((st = datamunge_plot_points(p, pxy, n, pxy + n, n, sp_t(""), white, 3.5)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(p, pxy, n, pxy + n, n, sp_t(""), kInk, 1.8)) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_TITLE, "Kernel intensity")) != DATAMUNGE_OK) goto done;
  if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                   sp_format("Gaussian \xCF\x83 = %.3g%s; integral %.1f for %zu points", sigma,
                             options->edge_correction ? ", edge-corrected" : "", integral, n))) != DATAMUNGE_OK)
    goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "x")) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "y")) != DATAMUNGE_OK) goto done;
  st = sp_aspect(p, 1);
done:
  datamunge_free(x);
  datamunge_free(z);
  datamunge_free(rows);
  datamunge_free(pxy);
  return st;
}

/* ------------------------------------------------------------------ weights and maps */

datamunge_status datamunge_stats_plot_weights_graph(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 xy,
                                                   datamunge_cmat_f64 w, datamunge_text title) {
  const datamunge_plot_RGB white = {255, 255, 255, 1.0};
  const size_t n = xy.rows;
  double *buf = NULL, *m0x, *m0y, *m1x, *m1y, *o0x, *o0y, *o1x, *o1y, *ix, *iy, *x, *y;
  size_t nm = 0, no = 0, ni = 0, neighbours = 0, i, j, pairs;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(sp_check_coordinates(xy, n, "plot_weights_graph"));
  DATAMUNGE_TRY(sp_check_weights(w, n, "plot_weights_graph"));
  if (n > 1 && n - 1 > SIZE_MAX / 16 / n) return sp_oom();
  pairs = n * (n - 1) / 2; /* at most one link per pair */
  buf = (double*)sp_alloc(8 * pairs + 4 * n, sizeof *buf);
  if (!buf) return sp_oom();
  m0x = buf, m0y = m0x + pairs, m1x = m0y + pairs, m1y = m1x + pairs;
  o0x = m1y + pairs, o0y = o0x + pairs, o1x = o0y + pairs, o1y = o1x + pairs;
  ix = o1y + pairs, iy = ix + n, x = iy + n, y = x + n;
  for (i = 0; i < n; ++i) {
    size_t k = 0;
    for (j = 0; j < n; ++j) {
      bool a, b;
      if (j != i && (sp_get(w, i, j) != 0 || sp_get(w, j, i) != 0)) ++k;
      if (sp_get(w, i, j) != 0 && j != i) ++neighbours;
      if (j <= i) continue;
      a = sp_get(w, i, j) != 0, b = sp_get(w, j, i) != 0;
      if (a && b)
        m0x[nm] = sp_get(xy, i, 0), m0y[nm] = sp_get(xy, i, 1), m1x[nm] = sp_get(xy, j, 0), m1y[nm] = sp_get(xy, j, 1), ++nm;
      else if (a || b)
        o0x[no] = sp_get(xy, i, 0), o0y[no] = sp_get(xy, i, 1), o1x[no] = sp_get(xy, j, 0), o1y[no] = sp_get(xy, j, 1), ++no;
    }
    if (k == 0) ix[ni] = sp_get(xy, i, 0), iy[ni] = sp_get(xy, i, 1), ++ni;
  }
  if (nm && (st = datamunge_plot_segments(p, m0x, nm, m0y, nm, m1x, nm, m1y, nm, kGrey, 1.0)) != DATAMUNGE_OK) goto done;
  if (no && (st = datamunge_plot_segments(p, o0x, no, o0y, no, o1x, no, o1y, no, kRed, 1.0)) != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) x[i] = sp_get(xy, i, 0), y[i] = sp_get(xy, i, 1);
  if ((st = datamunge_plot_points(p, x, n, y, n, sp_t(""), kInk, 3.5)) != DATAMUNGE_OK) goto done;
  if (ni) {
    if ((st = datamunge_plot_points(p, ix, ni, iy, ni, sp_t(""), kRed, 9)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, ix, ni, iy, ni, sp_t(""), white, 6)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, ix, ni, iy, ni, sp_t(""), kInk, 3.5)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = sp_set(p, DATAMUNGE_PLOT_SUBTITLE,
                   sp_format("%zu locations; %zu links (%zu one-way); mean %.2f neighbours; %zu isolated", n, nm + no,
                             no, (double)neighbours / (double)n, ni))) != DATAMUNGE_OK)
    goto done;
  st = sp_finish_map(p, xy, 0, 0);
done:
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_plot_spatial_values(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 xy,
                                                    const double* values, size_t n, datamunge_text title,
                                                    double cell_size, bool diverging) {
  datamunge_plot_ColorScale scale;
  datamunge_plot_RGB *palette = NULL, *colors = NULL;
  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  double lo = INFINITY, hi = -INFINITY;
  size_t i, np;
  datamunge_status st;
  DATAMUNGE_TRY(sp_check_coordinates(xy, n, "plot_spatial_values"));
  if (cell_size < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spatial_values: negative cell size");
  for (i = 0; i < n; ++i)
    if (isfinite(values[i])) lo = values[i] < lo ? values[i] : lo, hi = hi < values[i] ? values[i] : hi;
  if (!isfinite(lo)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spatial_values: no finite values");
  if (diverging) {
    double m = fabs(lo);
    if (m < fabs(hi)) m = fabs(hi);
    if (m < 1e-12) m = 1e-12;
    DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(-m, m, 0, NULL, 0, &scale));
    np = DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE;
  } else {
    DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(lo, hi > lo ? hi : lo + 1, NULL, 0, &scale));
    np = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  }
  palette = (datamunge_plot_RGB*)sp_alloc(np, sizeof *palette);
  colors = (datamunge_plot_RGB*)sp_alloc(n, sizeof *colors);
  if (!palette || !colors) {
    st = sp_oom();
    goto done;
  }
  if ((st = diverging ? datamunge_plot_diverging_colors(np, palette) : datamunge_plot_viridis_colors(np, palette)) !=
      DATAMUNGE_OK)
    goto done;
  scale.palette = palette, scale.n_palette = np;
  for (i = 0; i < n; ++i)
    if ((st = datamunge_plot_ColorScale_color(&scale, values[i], &colors[i])) != DATAMUNGE_OK) goto done;
  if ((st = sp_draw_cells(p, xy, colors, cell_size)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = sp_finish_map(p, xy, cell_size, 0)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_add_color_bar(p, &scale, &bar);
done:
  datamunge_free(palette);
  datamunge_free(colors);
  return st;
}

datamunge_status datamunge_stats_plot_spatial_residuals(datamunge_plot_PlotBuilder* map,
                                                       datamunge_plot_PlotBuilder* scatter, datamunge_cmat_f64 xy,
                                                       const double* residuals, size_t n, datamunge_cmat_f64 weights,
                                                       double cell_size, datamunge_text title) {
  double* rs = NULL;
  datamunge_stats_SpatialAutocorrelationOptions o;
  datamunge_stats_SpatialAutocorrelationTest t;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_stats_plot_spatial_values(map, xy, residuals, n, title, cell_size, true));
  DATAMUNGE_TRY(datamunge_stats_row_standardize(weights, &rs));
  o.randomisation = true, o.alternative = DATAMUNGE_STATS_SPATIAL_POSITIVE, o.permutations = 999, o.seed = 1;
  st = datamunge_stats_morans_i(residuals, n, datamunge_cmat_f64_of(rs, weights.rows, weights.cols), &o, &t);
  datamunge_free(rs);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(sp_set(map, DATAMUNGE_PLOT_SUBTITLE,
                       sp_format("Moran's I %.3f, permutation p = %.3f", t.statistic, t.permutation_p_value)));
  return datamunge_stats_plot_moran_scatter(scatter, residuals, n, weights, sp_t("Moran scatterplot of residuals"));
}
