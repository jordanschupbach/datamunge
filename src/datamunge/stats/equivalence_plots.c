/** @file equivalence_plots.c
 *  @brief Equivalence interval plot (C port of the C++ plot_equivalence()). */

#include <datamunge/stats/equivalence_plots.h>

#include <datamunge/base/alloc.h>

#include "detail/model_plot_helpers.h"

#include <math.h>

static datamunge_plot_RGB rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

static double shown(bool ratio_scale, double v) { return ratio_scale ? exp(v) : v; }

datamunge_status datamunge_stats_plot_equivalence(datamunge_plot_PlotBuilder* p,
                                                 const datamunge_stats_EquivalenceInterval* intervals, size_t n,
                                                 double lower_margin, double upper_margin, bool ratio_scale,
                                                 datamunge_text x_label) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED,
                                  grey = DATAMUNGE_STATS_PLOT_GREY, ink = DATAMUNGE_STATS_PLOT_INK;
  datamunge_text* labels;
  datamunge_status st;
  double ml, mu, ref, lo, hi, pad, top, bottom, left;
  size_t k, eq = 0, inc = 0, neq = 0, longest = 0;
  char sub[128];
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_equivalence: no intervals");
  if (!(upper_margin > lower_margin))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_equivalence: margins must increase");
  ml = shown(ratio_scale, lower_margin), mu = shown(ratio_scale, upper_margin), ref = shown(ratio_scale, 0);
  lo = ml, hi = mu;
  for (k = 0; k < n; ++k) {
    const datamunge_stats_EquivalenceInterval* r = &intervals[k];
    double a, b;
    if (!(r->lower <= r->upper))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_equivalence: interval limits reversed");
    a = shown(ratio_scale, r->lower), b = shown(ratio_scale, r->upper);
    lo = a < lo ? a : lo, hi = hi < b ? b : hi;
  }
  pad = 0.08 * (hi - lo);
  top = (double)n - 0.4, bottom = -0.6;
  labels = (datamunge_text*)datamunge_alloc(n * sizeof *labels);
  if (!labels) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_equivalence: out of memory");
#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)
  {
    const double px[4] = {ml, mu, mu, ml}, py[4] = {bottom, bottom, top, top};
    const double sx[2] = {ml, mu}, sb[2] = {bottom, bottom}, stp[2] = {top, top};
    CHECK(datamunge_plot_polygon(p, px, 4, py, 4, rgb(37, 99, 235, 0.10), true));
    CHECK(datamunge_plot_segments(p, sx, 2, sb, 2, sx, 2, stp, 2, blue, 1.4));
    CHECK(datamunge_plot_segments(p, &ref, 1, &bottom, 1, &ref, 1, &top, 1, ink, 1.0));
  }
  for (k = 0; k < n; ++k) {
    const datamunge_stats_EquivalenceInterval* r = &intervals[k];
    const double y = (double)(n - 1 - k), a = shown(ratio_scale, r->lower), b = shown(ratio_scale, r->upper);
    const double x0[3] = {a, a, b}, y0[3] = {y, y - 0.12, y - 0.12}, x1[3] = {b, a, b},
                 y1[3] = {y, y + 0.12, y + 0.12};
    const double e = shown(ratio_scale, r->estimate);
    datamunge_plot_RGB c = grey;
    if (r->lower > lower_margin && r->upper < upper_margin) c = blue, ++eq;
    else if (r->upper < lower_margin || r->lower > upper_margin) c = red, ++neq;
    else ++inc;
    CHECK(datamunge_plot_segments(p, x0, 3, y0, 3, x1, 3, y1, 3, c, 2.5));
    CHECK(datamunge_plot_points(p, &e, 1, &y, 1, datamunge_text_n(NULL, 0), c, 5));
    labels[n - 1 - k] = r->label;
  }
  for (k = 0; k < n; ++k) longest = longest < labels[k].size ? labels[k].size : longest;
  left = 7.0 * (double)longest + 30.0;
  CHECK(datamunge_plot_y_tick_labels(p, labels, n));
  CHECK(datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), 90.0 < left ? left : 90.0, 24, 72, 72));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Equivalence")));
  datamunge_text_snprintf(sub, sizeof sub, "%zu equivalent, %zu inconclusive, %zu not equivalent", eq, inc, neq);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL,
                                x_label.size ? x_label : datamunge_text_of(ratio_scale ? "Ratio" : "Difference")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_n(NULL, 0)));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - pad, hi + pad));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), bottom, top + 0.3));
#undef CHECK
  st = DATAMUNGE_OK;
done:
  datamunge_free(labels);
  return st;
}
