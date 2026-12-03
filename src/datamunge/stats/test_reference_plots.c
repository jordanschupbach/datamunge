/** @file test_reference_plots.c
 *  @brief Null distribution, rejection region and observed statistic (C port of the C++
 *         test_reference_plot()). */

#include <datamunge/stats/test_reference_plots.h>

#include <datamunge/base/alloc.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdbool.h>

#define LE "\xe2\x89\xa4" /* U+2264 */
#define GE "\xe2\x89\xa5" /* U+2265 */

/* Draws the rejection area under the density between from and to (as the C++ `shade`). */
static datamunge_status shade(datamunge_plot_PlotBuilder* p, const datamunge_stats_NullReference* r, double from,
                              double to, double top, double* xs, double* ys, double* grid) {
  static const datamunge_plot_RGB reject = {220, 38, 38, 0.55};
  size_t k;
  if (!(to > from)) return DATAMUNGE_OK;
  xs[0] = from, ys[0] = 0;
  datamunge_stats_detail_linspace(from, to, 120, grid);
  for (k = 0; k < 120; ++k) {
    double d;
    DATAMUNGE_TRY(datamunge_stats_null_reference_density(r, grid[k], &d));
    xs[k + 1] = grid[k], ys[k + 1] = top < d ? top : d;
  }
  xs[121] = to, ys[121] = 0;
  return datamunge_plot_polygon(p, xs, 122, ys, 122, reject, true);
}

datamunge_status datamunge_stats_test_reference_plot(datamunge_plot_PlotBuilder* p,
                                                    const datamunge_stats_NullReference* reference, double statistic,
                                                    datamunge_stats_Alternative alternative, double alpha,
                                                    datamunge_text statistic_name) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED,
                                  ink = DATAMUNGE_STATS_PLOT_INK;
  const bool discrete = reference->family == DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE;
  double lo, hi, pv, top = 0;
  double* buf = NULL;
  char nlo[64], nhi[64], nst[64];
  datamunge_text_buffer sub = {0};
  char* subtitle = NULL;
  bool has_region;
  datamunge_status st;
  if (!isfinite(statistic))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_reference_plot: statistic must be finite");
  DATAMUNGE_TRY(datamunge_stats_reference_critical_values(reference, alpha, alternative, &lo, &hi));
  DATAMUNGE_TRY(datamunge_stats_reference_p_value(reference, statistic, alternative, &pv));
  datamunge_text_snprintf(nlo, sizeof nlo, "%.3g", lo);
  datamunge_text_snprintf(nhi, sizeof nhi, "%.3g", hi);
  datamunge_text_snprintf(nst, sizeof nst, "%.3g", statistic);
  has_region = isfinite(lo) || isfinite(hi);
  datamunge_text_appendf(&sub, "observed %s, p = %.3g; ", nst, pv);
  if (!has_region) datamunge_text_appendf(&sub, "no outcome is significant at %g%%", 100 * alpha);
  else {
    datamunge_text_appendf(&sub, "reject at %g%% if ", 100 * alpha);
    if (isfinite(lo) && isfinite(hi)) datamunge_text_appendf(&sub, LE " %s or " GE " %s", nlo, nhi);
    else if (isfinite(lo)) datamunge_text_appendf(&sub, LE " %s", nlo);
    else datamunge_text_appendf(&sub, GE " %s", nhi);
  }
#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)
  if (discrete) {
    const size_t n = reference->support_size;
    double *x0, *y0, *x1, *y1, *rx0, *ry0, *rx1, *ry1, size = 0, a, b, pad;
    size_t k, nin = 0, nout = 0;
    if (n == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_reference_plot: discrete reference needs support points");
      goto done;
    }
    buf = (double*)datamunge_alloc(8 * n * sizeof *buf);
    if (!buf) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "test_reference_plot: out of memory");
      goto done;
    }
    x0 = buf, y0 = x0 + n, x1 = y0 + n, y1 = x1 + n, rx0 = y1 + n, ry0 = rx0 + n, rx1 = ry0 + n, ry1 = rx1 + n;
    for (k = 0; k < n; ++k) {
      const double s = reference->support[k], m = reference->mass[k];
      if (s <= lo || s >= hi) {
        rx0[nin] = s, ry0[nin] = 0, rx1[nin] = s, ry1[nin] = m, ++nin;
        size += m;
      } else {
        x0[nout] = s, y0[nout] = 0, x1[nout] = s, y1[nout] = m, ++nout;
      }
      top = top < m ? m : top;
    }
    if (nout) CHECK(datamunge_plot_segments(p, x0, nout, y0, nout, x1, nout, y1, nout, blue, 3.0));
    if (nin) CHECK(datamunge_plot_segments(p, rx0, nin, ry0, nin, rx1, nin, ry1, nin, red, 3.0));
    if (has_region) datamunge_text_appendf(&sub, "; size %.3g", size);
    a = reference->support[0], b = reference->support[n - 1], pad = 0.04 * (b - a) + 0.5;
    CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), (statistic < a ? statistic : a) - pad,
                                                   (b < statistic ? statistic : b) + pad));
  } else {
    const bool positive = reference->family == DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED ||
                          reference->family == DATAMUNGE_STATS_NULL_REFERENCE_F;
    const size_t ng = 400;
    double a, b, unused, *grid, *y, *xs, *ys, *g2, cap;
    size_t k;
    if (positive) a = 0.0;
    else CHECK(datamunge_stats_reference_critical_values(reference, 0.001, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &a,
                                                         &unused));
    CHECK(datamunge_stats_reference_critical_values(
        reference, 0.001, positive ? DATAMUNGE_STATS_ALTERNATIVE_GREATER : DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED,
        &unused, &b));
    if (!positive) {
      const double s = -fabs(statistic) * 1.1, t = fabs(statistic) * 1.1;
      a = s < a ? s : a, b = b < t ? t : b;
    } else {
      const double t = statistic * 1.1;
      b = b < t ? t : b;
    }
    buf = (double*)datamunge_alloc((2 * ng + 2 * 122 + 120) * sizeof *buf);
    if (!buf) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "test_reference_plot: out of memory");
      goto done;
    }
    grid = buf, y = grid + ng, xs = y + ng, ys = xs + 122, g2 = ys + 122;
    /* Positive laws start just above 0, where some densities are evaluated as 0 or infinity. */
    datamunge_stats_detail_linspace(positive ? 1e-4 * b : a, b, ng, grid);
    for (k = 0; k < ng; ++k) CHECK(datamunge_stats_null_reference_density(reference, grid[k], &y[k]));
    /* Chi-square and F with first df below 2 have an infinite density at 0: scale the axis to
       the density away from 0 and clip the spike. */
    for (k = positive && reference->df1 < 2 ? ng / 50 : 0; k < ng; ++k)
      if (isfinite(y[k])) top = top < y[k] ? y[k] : top;
    cap = top * 1.15;
    for (k = 0; k < ng; ++k) y[k] = isfinite(y[k]) ? (cap < y[k] ? cap : y[k]) : cap;
    if (isfinite(lo)) CHECK(shade(p, reference, a, lo, top, xs, ys, g2));
    if (isfinite(hi)) CHECK(shade(p, reference, hi, b, top, xs, ys, g2));
    CHECK(datamunge_plot_line(p, grid, ng, y, ng, datamunge_text_n(NULL, 0), blue, 2.2));
    CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), a, b));
  }
  CHECK(datamunge_plot_abline_v(p, statistic, ink, 2.0));
  CHECK(datamunge_text_take(&sub, &subtitle));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Null distribution and rejection region")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, statistic_name));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL,
                                datamunge_text_of(discrete ? "Null probability" : "Null density")));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, top * 1.2));
#undef CHECK
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(subtitle);
  datamunge_free(buf);
  return st;
}
