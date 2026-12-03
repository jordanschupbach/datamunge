/** @file extremal_plots.c
 *  @brief Cluster and extremal-index plots (C port of the C++ plot_clusters() and
 *         plot_extremal_index()). */

#include <datamunge/stats/extremal_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>

#include "detail/model_plot_helpers.h"

#include <math.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

datamunge_status datamunge_stats_plot_clusters(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                              double threshold, size_t run_length, size_t first, size_t last) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED,
                                  grey = DATAMUNGE_STATS_PLOT_GREY, ink = DATAMUNGE_STATS_PLOT_INK;
  static const datamunge_plot_RGB red_band = {220, 38, 38, 0.08}, blue_band = {37, 99, 235, 0.08};
  datamunge_stats_Declustered d = {0};
  datamunge_status st;
  double *buf = NULL, *tx, *ty, *span_lo, *span_hi, *bx, *by, *rx, *ry, *mx, *my, lo, hi;
  unsigned char* seen = NULL;
  size_t w, t, j, c, nb = 0, nr = 0, nm = 0, n_window = 0, n_clusters = 0;
  char sub[256];
  DATAMUNGE_TRY(datamunge_stats_decluster(data, n, threshold, run_length, &d));
  last = n < last ? n : last;
  if (first >= last) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: empty window");
    goto done;
  }
  w = last - first;
  buf = (double*)datamunge_alloc((2 * w + 2 * d.cluster_count + 4 * d.exceedance_count + 2 * d.cluster_count) *
                                 sizeof *buf);
  seen = (unsigned char*)datamunge_calloc(d.cluster_count ? d.cluster_count : 1, 1);
  if (!buf || !seen) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_clusters: out of memory");
    goto done;
  }
  tx = buf, ty = tx + w, span_lo = ty + w, span_hi = span_lo + d.cluster_count;
  bx = span_hi + d.cluster_count, by = bx + d.exceedance_count, rx = by + d.exceedance_count,
  ry = rx + d.exceedance_count, mx = ry + d.exceedance_count, my = mx + d.cluster_count;
  for (t = first; t < last; ++t) tx[t - first] = (double)t, ty[t - first] = data[t];
  /* std::ranges::min_element / max_element: the first extreme. */
  lo = ty[0], hi = ty[0];
  for (t = 1; t < w; ++t) {
    if (ty[t] < lo) lo = ty[t];
    if (hi < ty[t]) hi = ty[t];
  }
  /* Light band over each cluster's span inside the window. */
  for (c = 0; c < d.cluster_count; ++c) span_lo[c] = NAN, span_hi[c] = NAN;
  for (j = 0; j < d.exceedance_count; ++j) {
    const size_t k = d.cluster[j];
    const double x = (double)d.exceedance_index[j];
    span_lo[k] = isnan(span_lo[k]) ? x : (x < span_lo[k] ? x : span_lo[k]);
    span_hi[k] = isnan(span_hi[k]) ? x : (span_hi[k] < x ? x : span_hi[k]);
  }
  for (c = 0; c < d.cluster_count; ++c) {
    double a, b;
    if (span_hi[c] < (double)first || span_lo[c] >= (double)last) continue;
    a = span_lo[c] - 0.5, b = span_hi[c] + 0.5;
    {
      const double px[4] = {a, b, b, a}, py[4] = {lo, lo, hi, hi};
      CHECK(datamunge_plot_polygon(p, px, 4, py, 4, c % 2 ? red_band : blue_band, true));
    }
  }
  CHECK(datamunge_plot_line(p, tx, w, ty, w, datamunge_text_n(NULL, 0), grey, 1.0));
  CHECK(datamunge_plot_abline(p, threshold, 0.0, ink, 1.2));
  for (j = 0; j < d.exceedance_count; ++j) {
    t = d.exceedance_index[j];
    if (t < first || t >= last) continue;
    ++n_window;
    if (!seen[d.cluster[j]]) seen[d.cluster[j]] = 1, ++n_clusters;
    if (d.cluster[j] % 2) rx[nr] = (double)t, ry[nr++] = data[t];
    else bx[nb] = (double)t, by[nb++] = data[t];
  }
  for (c = 0; c < d.cluster_count; ++c) {
    t = d.cluster_maximum_index[c];
    if (t >= first && t < last) mx[nm] = (double)t, my[nm++] = d.cluster_maxima[c];
  }
  if (nb) CHECK(datamunge_plot_points(p, bx, nb, by, nb, datamunge_text_of("exceedances (alternate clusters)"), blue, 3.5));
  if (nr) CHECK(datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_n(NULL, 0), red, 3.5));
  if (nm) CHECK(datamunge_plot_points(p, mx, nm, my, nm, datamunge_text_of("cluster maximum"), ink, 6.5));
  if (nb) CHECK(datamunge_plot_points(p, bx, nb, by, nb, datamunge_text_n(NULL, 0), blue, 3.5));
  if (nr) CHECK(datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_n(NULL, 0), red, 3.5));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Exceedance clusters")));
  datamunge_text_snprintf(sub, sizeof sub, "u = %g, r = %zu: %zu exceedances in %zu clusters (whole series: %zu in %zu)",
                          threshold, run_length, n_window, n_clusters, d.exceedance_count, d.cluster_count);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Time index")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Value")));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.03 * (hi - lo),
                                                 hi + 0.22 * (hi - lo)));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  datamunge_free(seen);
  datamunge_stats_Declustered_free(&d);
  return st;
}

datamunge_status datamunge_stats_plot_extremal_index(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                                    const double* thresholds, size_t n_thresholds,
                                                    const datamunge_stats_ExtremalIndexOptions* options) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, light = DATAMUNGE_STATS_PLOT_LIGHT;
  static const datamunge_plot_RGB band = {37, 99, 235, 0.18};
  double *buf, *u, *th, *lo, *hi, low, ymin;
  size_t i;
  datamunge_status st;
  char sub[256], method[64], boot[64];
  if (n_thresholds < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_extremal_index: need at least two thresholds");
  buf = (double*)datamunge_alloc(4 * n_thresholds * sizeof *buf);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_extremal_index: out of memory");
  u = buf, th = u + n_thresholds, lo = th + n_thresholds, hi = lo + n_thresholds;
  for (i = 0; i < n_thresholds; ++i) {
    datamunge_stats_ExtremalIndex e;
    CHECK(datamunge_stats_extremal_index(data, n, thresholds[i], options, &e));
    u[i] = thresholds[i], th[i] = e.theta;
    lo[i] = isfinite(e.lower) ? e.lower : e.theta, hi[i] = isfinite(e.upper) ? e.upper : e.theta;
  }
  CHECK(datamunge_plot_abline(p, 1, 0.0, light, 1.0));
  if (options->bootstrap > 0) CHECK(datamunge_plot_ribbon(p, u, n_thresholds, lo, n_thresholds, hi, n_thresholds, band));
  CHECK(datamunge_plot_line(p, u, n_thresholds, th, n_thresholds, datamunge_text_n(NULL, 0), blue, 2.2));
  CHECK(datamunge_plot_points(p, u, n_thresholds, th, n_thresholds, datamunge_text_n(NULL, 0), blue, 4));
  low = lo[0];
  for (i = 1; i < n_thresholds; ++i)
    if (lo[i] < low) low = lo[i];
  low -= 0.1;
  ymin = 0.0 < low ? low : 0.0;
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Extremal index against threshold")));
  if (options->method == DATAMUNGE_STATS_EXTREMAL_INTERVALS) datamunge_text_snprintf(method, sizeof method, "intervals");
  else datamunge_text_snprintf(method, sizeof method, "runs (r = %zu)", options->run_length);
  boot[0] = '\0';
  if (options->bootstrap > 0)
    datamunge_text_snprintf(boot, sizeof boot, ", %g%% cluster bootstrap", 100 * options->confidence);
  datamunge_text_snprintf(sub, sizeof sub, "%s estimator%s; 1 = no clustering", method, boot);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Threshold u")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("\xce\xb8")));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ymin, 1.1));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  return st;
}
