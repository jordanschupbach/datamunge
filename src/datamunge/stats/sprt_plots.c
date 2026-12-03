/** @file sprt_plots.c
 *  @brief SPRT path plot.
 */
#include <datamunge/stats/sprt_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/stats/sequential.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status sp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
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

/** @brief Line layer with a printf-formatted label. */
static datamunge_status sp_line_labelled(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                         datamunge_plot_RGB color, double width, const char* format, double value) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  datamunge_text_appendf(&buffer, format, value);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = datamunge_plot_line(p, x, n, y, n, datamunge_text_of(s), color, width);
  datamunge_free(s);
  return st;
}

/** @brief Appends " (mean <s / c> observations)" when @p c is nonzero. */
static void sp_mean(datamunge_text_buffer* b, double s, size_t c) {
  if (c) datamunge_text_appendf(b, " (mean %.3g observations)", s / (double)c);
}

datamunge_status datamunge_stats_plot_sprt(datamunge_plot_PlotBuilder* p, double alpha, double beta,
                                           const datamunge_cvec_f64* increments, size_t npaths) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED,
                                  blue = DATAMUNGE_STATS_PLOT_BLUE, ink = DATAMUNGE_STATS_PLOT_INK;
  static const datamunge_plot_RGB up_band = {220, 38, 38, 0.08}, down_band = {37, 99, 235, 0.08},
                                  path_grey = {148, 163, 184, 0.45};
  datamunge_stats_SequentialProbabilityRatioTest design;
  size_t longest = 1, up = 0, down = 0, undecided = 0, total = 0, k, i;
  double n_up = 0, n_down = 0, lo, hi, a, b, xmax;
  size_t* start = NULL; /* path k occupies [start[k], start[k + 1]) */
  datamunge_stats_SequentialDecision* decision = NULL;
  double *x = NULL, *y = NULL, *rx, *ry, *bx, *by;
  size_t nr = 0, nb = 0;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_stats_SequentialProbabilityRatioTest_init(&design, alpha, beta));
  if (npaths == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_sprt: need at least one path");
  a = design.lower_boundary, b = design.upper_boundary;
  lo = a, hi = b;
  for (k = 0; k < npaths; ++k) {
    if (increments[k].size + 1 > SIZE_MAX / sizeof(double) / 4 - total)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sprt: out of memory");
    total += increments[k].size + 1;
  }
  /* x and y hold every path, then the stopping points (2 npaths <= 2 total). */
  start = (size_t*)datamunge_alloc((npaths + 1) * sizeof(size_t));
  decision = (datamunge_stats_SequentialDecision*)datamunge_alloc(npaths * sizeof(*decision));
  x = (double*)datamunge_alloc(3 * total * sizeof(double));
  y = (double*)datamunge_alloc(3 * total * sizeof(double));
  if (!start || !decision || !x || !y) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sprt: out of memory");
    goto done;
  }
  start[0] = 0;
  for (k = 0; k < npaths; ++k) {
    const datamunge_cvec_f64 inc = increments[k];
    datamunge_stats_SequentialProbabilityRatioTest test;
    size_t m = start[k], len;
    if ((st = datamunge_stats_SequentialProbabilityRatioTest_init(&test, alpha, beta)) != DATAMUNGE_OK) goto done;
    x[m] = 0, y[m] = 0, ++m;
    decision[k] = DATAMUNGE_STATS_SEQUENTIAL_CONTINUE;
    for (i = 0; i < inc.size; ++i) {
      const double v = inc.data[(ptrdiff_t)i * inc.stride];
      if (isnan(v)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_sprt: NaN increment");
        goto done;
      }
      if ((st = datamunge_stats_SequentialProbabilityRatioTest_observe(&test, v, &decision[k])) != DATAMUNGE_OK)
        goto done;
      x[m] = (double)(i + 1), y[m] = (double)test.log_likelihood_ratio;
      lo = y[m] < lo ? y[m] : lo, hi = hi < y[m] ? y[m] : hi;
      ++m;
      if (decision[k] != DATAMUNGE_STATS_SEQUENTIAL_CONTINUE) break;
    }
    start[k + 1] = m;
    len = m - start[k] - 1;
    longest = longest < len ? len : longest;
    {
      const double n = x[m - 1];
      if (decision[k] == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE) ++up, n_up += n;
      else if (decision[k] == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_NULL) ++down, n_down += n;
      else ++undecided;
    }
  }
  xmax = (double)longest;
  {
    const double top = hi + 0.15 * (hi - lo), bottom = lo - 0.1 * (hi - lo);
    const double px[4] = {0, xmax, xmax, 0}, uy[4] = {b, b, top, top}, ly[4] = {bottom, bottom, a, a};
    const double lx[2] = {0, xmax}, by2[2] = {b, b}, ay2[2] = {a, a};
    if ((st = datamunge_plot_polygon(p, px, 4, uy, 4, up_band, true)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_polygon(p, px, 4, ly, 4, down_band, true)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_abline(p, 0, 0.0, light, 1.0)) != DATAMUNGE_OK) goto done;
    if ((st = sp_line_labelled(p, lx, by2, 2, red, 1.8, "accept H1: log LR \xe2\x89\xa5 %.3g", b)) != DATAMUNGE_OK)
      goto done;
    if ((st = sp_line_labelled(p, lx, ay2, 2, blue, 1.8, "accept H0: log LR \xe2\x89\xa4 %.3g", a)) != DATAMUNGE_OK)
      goto done;
  }
  for (k = npaths; k-- > 1;) {
    const size_t s0 = start[k], m = start[k + 1] - s0;
    if ((st = datamunge_plot_line(p, x + s0, m, y + s0, m, datamunge_text_of(""), path_grey, 1.0)) != DATAMUNGE_OK)
      goto done;
  }
  /* Stopping points go after the paths in the same arrays. */
  rx = x + total, ry = y + total, bx = rx + npaths, by = ry + npaths;
  for (k = 0; k < npaths; ++k) {
    const size_t last = start[k + 1] - 1;
    if (decision[k] == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE) rx[nr] = x[last], ry[nr] = y[last], ++nr;
    if (decision[k] == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_NULL) bx[nb] = x[last], by[nb] = y[last], ++nb;
  }
  if ((st = datamunge_plot_line(p, x, start[1], y, start[1], datamunge_text_of(""), ink, 2.2)) != DATAMUNGE_OK)
    goto done;
  if (nr && (st = datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_of(""), red, npaths > 1 ? 2.5 : 5.0)) !=
                DATAMUNGE_OK)
    goto done;
  if (nb && (st = datamunge_plot_points(p, bx, nb, by, nb, datamunge_text_of(""), blue, npaths > 1 ? 2.5 : 5.0)) !=
                DATAMUNGE_OK)
    goto done;
  if (npaths > 1 && decision[0] != DATAMUNGE_STATS_SEQUENTIAL_CONTINUE) {
    const size_t last = start[1] - 1;
    if ((st = datamunge_plot_points(p, &x[last], 1, &y[last], 1, datamunge_text_of(""), ink, 5.5)) != DATAMUNGE_OK)
      goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Sequential probability ratio test"))) !=
      DATAMUNGE_OK)
    goto done;
  {
    datamunge_text_buffer sub = {0};
    char* s = NULL;
    datamunge_text_appendf(&sub, "%zu of %zu accept H1", up, npaths);
    sp_mean(&sub, n_up, up);
    datamunge_text_appendf(&sub, ", %zu accept H0", down);
    sp_mean(&sub, n_down, down);
    datamunge_text_appendf(&sub, ", %zu undecided", undecided);
    if ((st = datamunge_text_take(&sub, &s)) != DATAMUNGE_OK) goto done;
    st = sp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%s", s);
    datamunge_free(s);
    if (st != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Observations"))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Cumulative log likelihood ratio"))) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, xmax)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo));
done:
  datamunge_free(y);
  datamunge_free(x);
  datamunge_free(decision);
  datamunge_free(start);
  return st;
}
