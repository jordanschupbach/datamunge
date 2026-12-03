/** @file sensitivity_plots.c
 *  @brief Rosenbaum bound and E-value figures.
 */
#include <datamunge/causal/sensitivity_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/causal/evalue.h>

#include "../stats/detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

/** @brief printf-formats into a new NUL-terminated string (numbers as in the C locale). */
static datamunge_status sp_format(char** out, const char* format, ...) {
  datamunge_text_buffer buffer = {0};
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  return datamunge_text_take(&buffer, out);
}

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status sp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

datamunge_status datamunge_causal_plot_rosenbaum(datamunge_plot_PlotBuilder* p,
                                                 const datamunge_causal_RosenbaumBound* bounds, size_t n,
                                                 double alpha) {
  static const datamunge_plot_RGB band = {37, 99, 235, 0.15}, blue = DATAMUNGE_STATS_PLOT_BLUE,
                                  grey = DATAMUNGE_STATS_PLOT_GREY, red = DATAMUNGE_STATS_PLOT_RED,
                                  ink = DATAMUNGE_STATS_PLOT_INK;
  double *buf, *g, *up, *lo, *rx, *ry, crossing = NAN;
  char* sub = NULL;
  size_t k;
  datamunge_status st = DATAMUNGE_OK;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rosenbaum: need at least two bounds");
  if (!(alpha > 0 && alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rosenbaum: alpha must lie in (0, 1)");
  for (k = 1; k < n; ++k)
    if (!(bounds[k].gamma > bounds[k - 1].gamma))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rosenbaum: gamma must increase");
  if (n > SIZE_MAX / sizeof(double) / 7) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rosenbaum: out of memory");
  buf = (double*)datamunge_alloc(7 * n * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_rosenbaum: out of memory");
  g = buf, up = g + n, lo = up + n, rx = lo + n, ry = rx + 2 * n;
  for (k = 0; k < n; ++k) g[k] = bounds[k].gamma, up[k] = bounds[k].p_upper, lo[k] = bounds[k].p_lower;
  if (up[0] >= alpha)
    crossing = g[0];
  else
    for (k = 1; k < n; ++k)
      if (up[k] >= alpha) {
        crossing = g[k - 1] + (alpha - up[k - 1]) / (up[k] - up[k - 1]) * (g[k] - g[k - 1]);
        break;
      }
  for (k = 0; k < n; ++k) rx[k] = g[k], ry[k] = lo[k];
  for (k = 0; k < n; ++k) rx[n + k] = g[n - 1 - k], ry[n + k] = up[n - 1 - k];
  if ((st = datamunge_plot_polygon(p, rx, 2 * n, ry, 2 * n, band, true)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_line(p, g, n, up, n, datamunge_text_of("upper bound"), blue, 2.2)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_line(p, g, n, lo, n, datamunge_text_of("lower bound"), grey, 1.6)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_abline(p, alpha, 0.0, red, 1.2)) != DATAMUNGE_OK) goto done;
  if (isfinite(crossing) && (st = datamunge_plot_abline_v(p, crossing, ink, 1.0)) != DATAMUNGE_OK) goto done;
  st = isfinite(crossing) ? sp_format(&sub, "upper p-value reaches %g at Γ ≈ %.2f", alpha, crossing)
                          : sp_format(&sub, "upper p-value stays below %g up to Γ = %.3g", alpha, g[n - 1]);
  if (st != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_TITLE, "Sensitivity to hidden bias")) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_SUBTITLE, sub)) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_X_LABEL, "Γ (allowed odds of differential assignment)")) != DATAMUNGE_OK) goto done;
  if ((st = sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "One-sided p-value")) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.2);
done:
  datamunge_free(sub);
  datamunge_free(buf);
  return st;
}

/** @brief Number of points on an E-value curve. */
enum { SP_CURVE = 120 };

/** @brief The curve RR_UD = rr (x - 1) / (x - rr) for x > rr, cropped to the plot (x and y up to top). */
static datamunge_status sp_curve(datamunge_plot_PlotBuilder* p, double rr, double top, datamunge_plot_RGB c,
                                 const char* name) {
  double t[SP_CURVE], x[SP_CURVE], y[SP_CURVE];
  const double x0 = rr * (top - 1) / (top - rr); /* where RR_UD reaches the top */
  size_t i;
  datamunge_stats_detail_linspace(0.0, 1.0, SP_CURVE, t);
  for (i = 0; i < SP_CURVE; ++i) {
    const double xv = x0 * pow(top / x0, t[i]);
    x[i] = xv, y[i] = rr * (xv - 1) / (xv - rr);
  }
  return datamunge_plot_line(p, x, SP_CURVE, y, SP_CURVE, datamunge_text_of(name), c, 2.2);
}

/** @brief Point at (v, v) with an "E = v" label at (v + dx, v + dy). */
static datamunge_status sp_marked(datamunge_plot_PlotBuilder* p, double v, double dx, double dy,
                                  datamunge_plot_RGB c) {
  char* s = NULL;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_plot_points(p, &v, 1, &v, 1, datamunge_text_of(""), c, 6));
  DATAMUNGE_TRY(sp_format(&s, "E = %.2f", v));
  st = datamunge_plot_text(p, v + dx, v + dy, datamunge_text_of(s), c, 12, 0.5);
  datamunge_free(s);
  return st;
}

datamunge_status datamunge_causal_plot_evalue(datamunge_plot_PlotBuilder* p, double risk_ratio, double lower,
                                              double upper, const double* be, size_t nexposure, const double* bo,
                                              size_t noutcome, const datamunge_text* names, size_t nnames) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, grey = DATAMUNGE_STATS_PLOT_GREY,
                                  light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED;
  datamunge_causal_EValue e;
  double target, top, dx, dy;
  char* s = NULL;
  size_t k;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_causal_e_value(risk_ratio, lower, upper, &e));
  if (risk_ratio == 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_evalue: a risk ratio of 1 needs no confounding");
  if (nexposure != noutcome || nnames != nexposure)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_evalue: one exposure ratio, outcome ratio and name per benchmark");
  for (k = 0; k < nexposure; ++k)
    if (!(be[k] >= 1) || !(bo[k] >= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_evalue: benchmark ratios must be at least 1");
  target = risk_ratio < 1 ? 1 / risk_ratio : risk_ratio;
  top = e.point * 2.6;
  for (k = 0; k < nexposure; ++k) {
    const double a = be[k] * 1.15, b = bo[k] * 1.15;
    if (top < a) top = a;
    if (top < b) top = b;
  }
  DATAMUNGE_TRY(sp_format(&s, "explains away RR = %.3g", risk_ratio));
  st = sp_curve(p, target, top, blue, s);
  datamunge_free(s), s = NULL;
  DATAMUNGE_TRY(st);
  if (isfinite(e.limit) && e.limit > 1) {
    const double lim = risk_ratio >= 1 ? lower : upper;
    DATAMUNGE_TRY(sp_format(&s, "explains away limit %.3g", lim));
    st = sp_curve(p, lim < 1 ? 1 / lim : lim, top, grey, s);
    datamunge_free(s), s = NULL;
    DATAMUNGE_TRY(st);
  }
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0, 1, light, 1.0));
  /* Text is centred on its anchor: the estimate's label goes up and right (between its curve and
     the diagonal), the limit's down and right (below its curve), benchmark labels above. */
  dx = 0.13 * (top - 1), dy = 0.05 * (top - 1);
  DATAMUNGE_TRY(sp_marked(p, e.point, dx, dy, blue));
  if (isfinite(e.limit) && e.limit > 1) DATAMUNGE_TRY(sp_marked(p, e.limit, dx, -2 * dy, grey));
  if (nexposure) {
    DATAMUNGE_TRY(datamunge_plot_points(p, be, nexposure, bo, noutcome, datamunge_text_of("benchmark"), red, 6));
    for (k = 0; k < nexposure; ++k) DATAMUNGE_TRY(datamunge_plot_text(p, be[k], bo[k] + dy, names[k], red, 12, 0.5));
  }
  DATAMUNGE_TRY(sp_text(p, DATAMUNGE_PLOT_TITLE, "E-value contours"));
  DATAMUNGE_TRY(isfinite(e.limit) ? sp_format(&s, "E-value %.3g for the estimate, %.3g for the limit", e.point, e.limit)
                                  : sp_format(&s, "E-value %.3g for the estimate", e.point));
  st = sp_text(p, DATAMUNGE_PLOT_SUBTITLE, s);
  datamunge_free(s);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(sp_text(p, DATAMUNGE_PLOT_X_LABEL, "Confounder–exposure risk ratio RR_EU"));
  DATAMUNGE_TRY(sp_text(p, DATAMUNGE_PLOT_Y_LABEL, "Confounder–outcome risk ratio RR_UD"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 1, top));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 1, top * 1.15);
}
