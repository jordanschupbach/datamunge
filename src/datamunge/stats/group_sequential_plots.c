/** @file group_sequential_plots.c
 *  @brief Boundary and spending plots.
 */
#include <datamunge/stats/group_sequential_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status gp_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Hands over a text buffer as a NUL-terminated string. */
static datamunge_status gp_take(datamunge_text_buffer* b, char** out) { return datamunge_text_take(b, out); }

/** @brief Line layer with a printf-formatted label. */
static datamunge_status gp_line_labelled(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                         size_t ny, datamunge_plot_RGB color, double width, const char* format, ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(gp_take(&buffer, &s));
  st = datamunge_plot_line(p, x, nx, y, ny, datamunge_text_of(s), color, width);
  datamunge_free(s);
  return st;
}

/** @brief Sets one of the plot's texts from a printf format. */
static datamunge_status gp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(gp_take(&buffer, &s));
  st = gp_text(p, which, s);
  datamunge_free(s);
  return st;
}

/** @brief The boundary panel. @p work has room for 4 (k + 2) doubles. */
static datamunge_status gp_boundaries(datamunge_plot_PlotBuilder* b, const double* t, size_t k, const double* efficacy,
                                      size_t nefficacy, const double* futility, size_t nfutility,
                                      const double* observed_z, size_t nz, double* work) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED,
                                  blue = DATAMUNGE_STATS_PLOT_BLUE, ink = DATAMUNGE_STATS_PLOT_INK;
  static const datamunge_plot_RGB up_band = {220, 38, 38, 0.12}, down_band = {37, 99, 235, 0.12};
  double *ux = work, *uy = ux + k + 2, *lx = uy + k + 2, *ly = lx + k + 2;
  double lo = futility[0], hi = efficacy[0];
  size_t i;
  datamunge_text_buffer decision = {0};
  char* s = NULL;
  datamunge_status st;
  for (i = 1; i < nfutility; ++i) lo = futility[i] < lo ? futility[i] : lo;
  for (i = 1; i < nefficacy; ++i) hi = hi < efficacy[i] ? efficacy[i] : hi;
  for (i = 0; i < nz; ++i) {
    lo = observed_z[i] < lo ? observed_z[i] : lo;
    hi = hi < observed_z[i] ? observed_z[i] : hi;
  }
  lo = (0.0 < lo ? 0.0 : lo) - 0.6, hi += 0.6;
  /* Stop regions as polygons over the step boundaries between looks. */
  ux[0] = t[0], uy[0] = hi, lx[0] = t[0], ly[0] = lo;
  for (i = 0; i < k; ++i) ux[i + 1] = t[i], uy[i + 1] = efficacy[i];
  ux[k + 1] = t[k - 1], uy[k + 1] = hi;
  for (i = 0; i < k; ++i) lx[i + 1] = t[i], ly[i + 1] = futility[i];
  lx[k + 1] = t[k - 1], ly[k + 1] = lo;
  DATAMUNGE_TRY(datamunge_plot_polygon(b, ux, k + 2, uy, k + 2, up_band, true));
  DATAMUNGE_TRY(datamunge_plot_polygon(b, lx, k + 2, ly, k + 2, down_band, true));
  DATAMUNGE_TRY(datamunge_plot_abline(b, 0, 0.0, light, 1.0));
  DATAMUNGE_TRY(datamunge_plot_line(b, t, k, efficacy, nefficacy, datamunge_text_of("efficacy (reject)"), red, 2.2));
  DATAMUNGE_TRY(datamunge_plot_points(b, t, k, efficacy, nefficacy, datamunge_text_of(""), red, 4.5));
  DATAMUNGE_TRY(datamunge_plot_line(b, t, k, futility, nfutility, datamunge_text_of("futility (accept)"), blue, 2.2));
  DATAMUNGE_TRY(datamunge_plot_points(b, t, k, futility, nfutility, datamunge_text_of(""), blue, 4.5));
  if (nz == 0) {
    datamunge_text_appendf(&decision, "no data yet");
  } else {
    /* The trial ends at the first efficacy crossing; later statistics are not drawn. */
    size_t shown = nz;
    for (i = 0; i < nz; ++i)
      if (observed_z[i] >= efficacy[i]) {
        shown = i + 1;
        break;
      }
    DATAMUNGE_TRY(datamunge_plot_line(b, t, shown, observed_z, shown, datamunge_text_of("observed Z"), ink, 1.8));
    DATAMUNGE_TRY(datamunge_plot_points(b, t, shown, observed_z, shown, datamunge_text_of(""), ink, 5.5));
    /* The subtitle describes the first look that stops, or else the last look. */
    for (i = 0; i < nz; ++i)
      if (observed_z[i] >= efficacy[i] || observed_z[i] < futility[i] || i + 1 == nz) break;
    if (observed_z[i] >= efficacy[i])
      datamunge_text_appendf(&decision, "look %zu: Z = %.3g \xe2\x89\xa5 %.3g, stop for efficacy", i + 1,
                             observed_z[i], efficacy[i]);
    else if (observed_z[i] < futility[i])
      datamunge_text_appendf(&decision, "look %zu: Z = %.3g < %.3g, futility (non-binding)", i + 1, observed_z[i],
                             futility[i]);
    else
      datamunge_text_appendf(&decision, "look %zu: Z = %.3g between boundaries, continue", i + 1, observed_z[i]);
  }
  DATAMUNGE_TRY(gp_take(&decision, &s));
  st = gp_text(b, DATAMUNGE_PLOT_TITLE, "Group-sequential boundaries");
  if (st == DATAMUNGE_OK) st = gp_text(b, DATAMUNGE_PLOT_SUBTITLE, s);
  datamunge_free(s);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(gp_text(b, DATAMUNGE_PLOT_X_LABEL, "Information fraction"));
  DATAMUNGE_TRY(gp_text(b, DATAMUNGE_PLOT_Y_LABEL, "Z statistic"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(b), 0, 1.02));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(b), lo, hi + 0.15 * (hi - lo));
}

/** @brief The spending panel. @p work has room for 303 + 2 k doubles. */
static datamunge_status gp_spending(datamunge_plot_PlotBuilder* s, const double* t, size_t k,
                                    const double* cumulative_alpha, const datamunge_stats_AlphaSpending* as,
                                    const datamunge_stats_AlphaSpending* bs, double inflation, double* work) {
  static const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, blue = DATAMUNGE_STATS_PLOT_BLUE;
  double *g = work, *ya = g + 101, *yb = ya + 101, *pa = yb + 101, *pb = pa + k;
  size_t i;
  datamunge_stats_detail_linspace(0, 1, 101, g);
  for (i = 0; i < 101; ++i) {
    double v;
    DATAMUNGE_TRY(datamunge_stats_alpha_spent(g[i], as, &v));
    ya[i] = v / as->alpha;
    DATAMUNGE_TRY(datamunge_stats_alpha_spent(g[i], bs, &v));
    yb[i] = v / bs->alpha;
  }
  DATAMUNGE_TRY(gp_line_labelled(s, g, 101, ya, 101, red, 2.0, "\xce\xb1 spent (total %g)", as->alpha));
  DATAMUNGE_TRY(gp_line_labelled(s, g, 101, yb, 101, blue, 2.0, "\xce\xb2 spent (total %g)", bs->alpha));
  for (i = 0; i < k; ++i) {
    double v;
    pa[i] = cumulative_alpha[i] / as->alpha;
    DATAMUNGE_TRY(datamunge_stats_alpha_spent(t[i], bs, &v));
    pb[i] = v / bs->alpha;
  }
  DATAMUNGE_TRY(datamunge_plot_points(s, t, k, pa, k, datamunge_text_of(""), red, 4.5));
  DATAMUNGE_TRY(datamunge_plot_points(s, t, k, pb, k, datamunge_text_of(""), blue, 4.5));
  DATAMUNGE_TRY(gp_text(s, DATAMUNGE_PLOT_TITLE, "Error spending"));
  DATAMUNGE_TRY(
      gp_textf(s, DATAMUNGE_PLOT_SUBTITLE, "maximum information %.3f \xc3\x97 fixed design", inflation));
  DATAMUNGE_TRY(gp_text(s, DATAMUNGE_PLOT_X_LABEL, "Information fraction"));
  DATAMUNGE_TRY(gp_text(s, DATAMUNGE_PLOT_Y_LABEL, "Proportion of total spent"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(s), 0, 1));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(s), 0, 1.3);
}

datamunge_status datamunge_stats_plot_group_sequential(
    datamunge_plot_PlotBuilder* boundaries, datamunge_plot_PlotBuilder* spending, const double* fractions, size_t k,
    const double* efficacy, size_t nefficacy, const double* futility, size_t nfutility, const double* cumulative_alpha,
    size_t ncumulative_alpha, const datamunge_stats_AlphaSpending* alpha_spending,
    const datamunge_stats_AlphaSpending* beta_spending, double inflation, const double* observed_z, size_t nz) {
  double* work;
  size_t i;
  datamunge_status st;
  if (nz > k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_group_sequential: more statistics than looks");
  for (i = 0; i < nz; ++i)
    if (isnan(observed_z[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_group_sequential: NaN statistic");
  if (k == 0 || nefficacy < k || nfutility < k || ncumulative_alpha < k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_group_sequential: design arrays shorter than the fractions");
  if (k > SIZE_MAX / sizeof(double) / 8) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_sequential: out of memory");
  work = (double*)datamunge_alloc((4 * (k + 2) + 303 + 2 * k) * sizeof(double));
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_sequential: out of memory");
  st = gp_boundaries(boundaries, fractions, k, efficacy, nefficacy, futility, nfutility, observed_z, nz, work);
  if (st == DATAMUNGE_OK)
    st = gp_spending(spending, fractions, k, cumulative_alpha, alpha_spending, beta_spending, inflation, work);
  datamunge_free(work);
  return st;
}
