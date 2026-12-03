/** @file power_plots.c
 *  @brief Power curves and contour map.
 */
#include <datamunge/stats/power_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status pp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

/** @brief The power at (e, n), checked to lie in [0, 1]. */
static datamunge_status pp_eval(datamunge_stats_PowerFunction power, void* user, double e, size_t n, double* out) {
  double v = 0;
  DATAMUNGE_TRY(power(e, n, &v, user));
  if (!(v >= 0 && v <= 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_power: power must lie in [0, 1]");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Grid sizes of the curves and the map. */
enum { PP_GRID = 120, PP_EFFECTS = 50, PP_MAX_SIZES = 61 };

/** @brief The curve panel. */
static datamunge_status pp_curves(datamunge_plot_PlotBuilder* p, datamunge_stats_PowerFunction power, void* user,
                                  double e0, double e1, const size_t* sizes, size_t nsizes, double target,
                                  datamunge_text effect_label) {
  static const datamunge_plot_RGB palette[6] = {{191, 219, 254, 1.0}, {147, 197, 253, 1.0}, {96, 165, 250, 1.0},
                                                {59, 130, 246, 1.0},  {37, 99, 235, 1.0},   {30, 64, 175, 1.0}};
  static const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED;
  double grid[PP_GRID], y[PP_GRID];
  size_t k, i;
  DATAMUNGE_TRY(datamunge_plot_segments(p, &e0, 1, &target, 1, &e1, 1, &target, 1, red, 1.0));
  datamunge_stats_detail_linspace(e0, e1, PP_GRID, grid);
  for (k = 0; k < nsizes; ++k) {
    const double t = nsizes == 1 ? 1.0 : (double)k / (double)(nsizes - 1);
    const size_t step = 1 + (size_t)(t * (6 - 2) + 0.5);
    const datamunge_plot_RGB c = palette[step < 5 ? step : 5];
    datamunge_plot_RGB ink;
    size_t at = PP_GRID - 1;
    datamunge_text_buffer label = {0};
    char* s = NULL;
    double lx, edge;
    datamunge_status st;
    for (i = 0; i < PP_GRID; ++i) DATAMUNGE_TRY(pp_eval(power, user, grid[i], sizes[k], &y[i]));
    DATAMUNGE_TRY(datamunge_plot_line(p, grid, PP_GRID, y, PP_GRID, datamunge_text_of(""), c, 2.2));
    /* Label each curve above the plateau, where it first reaches power 0.95 (or near the right edge). */
    for (i = 0; i < PP_GRID; ++i)
      if (y[i] >= 0.95) {
        at = i;
        break;
      }
    ink.r = 0 < c.r - 60 ? c.r - 60 : 0;
    ink.g = 0 < c.g - 60 ? c.g - 60 : 0;
    ink.b = 0 < c.b - 40 ? c.b - 40 : 0;
    ink.alpha = 1.0;
    edge = e1 - 0.06 * (e1 - e0);
    lx = edge < grid[at] ? edge : grid[at];
    datamunge_text_appendf(&label, "n = %zu", sizes[k]);
    DATAMUNGE_TRY(datamunge_text_take(&label, &s));
    st = datamunge_plot_text(p, lx, 1.07, datamunge_text_of(s), ink, 11, 0.5);
    datamunge_free(s);
    DATAMUNGE_TRY(st);
  }
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Power curves")));
  DATAMUNGE_TRY(pp_textf(p, DATAMUNGE_PLOT_SUBTITLE,
                         "red line: target power %g; labels where each curve reaches 0.95", target));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, effect_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Power")));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), e0, e1));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.18);
}

/** @brief The map panel. */
static datamunge_status pp_map(datamunge_plot_PlotBuilder* p, datamunge_stats_PowerFunction power, void* user,
                               double e0, double e1, size_t nlo, size_t nhi, double target, datamunge_text effect_label,
                               datamunge_text n_label) {
  static const datamunge_plot_RGB white = {255, 255, 255, 1.0}, red = DATAMUNGE_STATS_PLOT_RED;
  double nx[PP_MAX_SIZES], ey[PP_EFFECTS];
  datamunge_plot_RGB viridis[24];
  datamunge_cvec_f64 image_rows[PP_MAX_SIZES], contour_rows[PP_EFFECTS];
  double* z; /* z_image (nx rows of ey) then z_contour (ey rows of nx) */
  size_t nnx = 0, i, j;
  const size_t steps = nhi - nlo < 60 ? nhi - nlo : 60;
  datamunge_status st = DATAMUNGE_OK;
  /* Contour map over an integer grid of sample sizes. */
  for (i = 0; i <= steps; ++i) {
    const size_t n =
        nlo + (size_t)llround((double)i * (double)(nhi - nlo) / (double)steps);
    if (nnx == 0 || (double)n > nx[nnx - 1]) nx[nnx++] = (double)n;
  }
  datamunge_stats_detail_linspace(e0, e1, PP_EFFECTS, ey);
  z = (double*)datamunge_alloc(2 * PP_MAX_SIZES * PP_EFFECTS * sizeof(double));
  if (!z) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_power: out of memory");
  for (i = 0; i < nnx; ++i)
    for (j = 0; j < PP_EFFECTS; ++j) {
      double v = 0;
      if ((st = pp_eval(power, user, ey[j], (size_t)nx[i], &v)) != DATAMUNGE_OK) goto done;
      z[i * PP_EFFECTS + j] = z[PP_MAX_SIZES * PP_EFFECTS + j * nnx + i] = v;
    }
  for (i = 0; i < nnx; ++i) image_rows[i] = datamunge_cvec_f64_of(z + i * PP_EFFECTS, PP_EFFECTS);
  for (j = 0; j < PP_EFFECTS; ++j) contour_rows[j] = datamunge_cvec_f64_of(z + PP_MAX_SIZES * PP_EFFECTS + j * nnx, nnx);
  if ((st = datamunge_plot_viridis_colors(24, viridis)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_image(p, nx, nnx, ey, PP_EFFECTS, image_rows, nnx, viridis, 24, 0.0, 1.0)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_contour(p, nx, nnx, ey, PP_EFFECTS, contour_rows, PP_EFFECTS, 0.5, white, 1.2)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_contour(p, nx, nnx, ey, PP_EFFECTS, contour_rows, PP_EFFECTS, 0.95, white, 1.2)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_contour(p, nx, nnx, ey, PP_EFFECTS, contour_rows, PP_EFFECTS, target, red, 2.6)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Power map"))) != DATAMUNGE_OK)
    goto done;
  if ((st = pp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "contours at 0.5, %g (red) and 0.95; yellow = high power",
                     target)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, n_label)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, effect_label);
done:
  datamunge_free(z);
  return st;
}

datamunge_status datamunge_stats_plot_power(datamunge_plot_PlotBuilder* curves, datamunge_plot_PlotBuilder* map,
                                            datamunge_stats_PowerFunction power, void* user, const double* effects,
                                            size_t neffects, const size_t* sample_sizes, size_t nsizes, double target,
                                            datamunge_text effect_label, datamunge_text n_label) {
  size_t i;
  int ok = neffects >= 2;
  for (i = 1; ok && i < neffects; ++i)
    if (effects[i] < effects[i - 1]) ok = 0; /* std::is_sorted */
  for (i = 1; ok && i < neffects; ++i)
    if (effects[i - 1] == effects[i]) ok = 0; /* std::adjacent_find */
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_power: effects must be increasing with at least two values");
  ok = nsizes >= 2;
  for (i = 1; ok && i < nsizes; ++i)
    if (sample_sizes[i] <= sample_sizes[i - 1]) ok = 0;
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_power: sample sizes must be increasing with at least two values");
  if (!(target > 0 && target < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_power: target must lie in (0, 1)");
  DATAMUNGE_TRY(pp_curves(curves, power, user, effects[0], effects[neffects - 1], sample_sizes, nsizes, target,
                          effect_label));
  return pp_map(map, power, user, effects[0], effects[neffects - 1], sample_sizes[0], sample_sizes[nsizes - 1], target,
                effect_label, n_label);
}
