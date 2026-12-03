/** @file p_value_plots.c
 *  @brief P-value histogram, Benjamini-Hochberg and volcano plots (C port of the C++
 *         p_value_plots.cpp). */

#include <datamunge/stats/p_value_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/stats/discovery_bounds.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdlib.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status check_p(const double* p, size_t n, const char* who) {
  size_t i;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: no p-values", who);
  for (i = 0; i < n; ++i)
    if (!(p[i] >= 0 && p[i] <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: p-values must lie in [0, 1]", who);
  return DATAMUNGE_OK;
}

static datamunge_status check_q(double q, const char* who) {
  if (!(q > 0 && q < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: q must lie in (0, 1)", who);
  return DATAMUNGE_OK;
}

static int by_value(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

/* Sorted copy of p (values in [0, 1]; the order of +0 and -0 is immaterial to the plots). */
static double* sorted_copy(const double* p, size_t n) {
  double* s = (double*)datamunge_alloc(n * sizeof *s);
  size_t i;
  if (!s) return NULL;
  for (i = 0; i < n; ++i) s[i] = p[i];
  qsort(s, n, sizeof *s, by_value);
  return s;
}

/* Number of BH rejections over the sorted p-values. */
static size_t bh_count(const double* s, size_t n, double q) {
  const double m = (double)n;
  size_t i, k = 0;
  for (i = 0; i < n; ++i)
    if (s[i] <= (double)(i + 1) * q / m) k = i + 1;
  return k;
}

datamunge_status datamunge_stats_plot_p_value_histogram(datamunge_plot_PlotBuilder* p, const double* pvalues,
                                                       size_t n, size_t bins) {
  static const datamunge_plot_RGB fill = {191, 219, 254, 1.0}, red = DATAMUNGE_STATS_PLOT_RED;
  const double threshold = 0.5;
  double *count, *qv = NULL, w, nn, top = 1, pi0;
  size_t b, i;
  datamunge_status st;
  char label[96], sub[128];
  DATAMUNGE_TRY(check_p(pvalues, n, "plot_p_value_histogram"));
  if (bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_p_value_histogram: need at least one bin");
  nn = (double)n, w = 1.0 / (double)bins;
  count = (double*)datamunge_calloc(bins, sizeof *count);
  if (!count) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_p_value_histogram: out of memory");
  for (i = 0; i < n; ++i) {
    const size_t c = (size_t)(pvalues[i] / w);
    count[c < bins - 1 ? c : bins - 1] += 1;
  }
  for (b = 0; b < bins; ++b) {
    const double a = w * (double)b, e = a + w, h = count[b] / (nn * w);
    if (h > 0) {
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, h, h};
      CHECK(datamunge_plot_polygon(p, px, 4, py, 4, fill, true));
    }
    top = top < h ? h : top;
  }
  qv = (double*)datamunge_alloc(n * sizeof *qv);
  if (!qv) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_p_value_histogram: out of memory");
    goto done;
  }
  CHECK(datamunge_stats_storey_qvalues(pvalues, n, &threshold, 1, 1, &pi0, qv));
  {
    const double lx[2] = {0, 1}, ly[2] = {pi0, pi0};
    datamunge_text_snprintf(label, sizeof label, "estimated null level \xcf\x80" "0 = %.3g", pi0);
    CHECK(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(label), red, 2.0));
  }
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("P-value histogram")));
  datamunge_text_snprintf(sub, sizeof sub, "%zu tests; estimated null fraction %.3g", n, pi0);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("p-value")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Density")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, 1));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, top * 1.2));
  st = DATAMUNGE_OK;
done:
  datamunge_free(count);
  datamunge_free(qv);
  return st;
}

datamunge_status datamunge_stats_plot_benjamini_hochberg(datamunge_plot_PlotBuilder* p, const double* pvalues,
                                                        size_t n, double q) {
  static const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, ink = DATAMUNGE_STATS_PLOT_INK,
                                  slate = {100, 116, 139, 0.7};
  double *s, *buf = NULL, *rx, *ry, *ax, *ay, m, fl, first;
  size_t i, k, nr = 0, na = 0;
  datamunge_status st;
  char sub[160];
  DATAMUNGE_TRY(check_p(pvalues, n, "plot_benjamini_hochberg"));
  DATAMUNGE_TRY(check_q(q, "plot_benjamini_hochberg"));
  s = sorted_copy(pvalues, n);
  buf = (double*)datamunge_alloc(4 * n * sizeof *buf);
  if (!s || !buf) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_benjamini_hochberg: out of memory");
    goto done;
  }
  k = bh_count(s, n, q);
  m = (double)n;
  first = s[0] > 0 ? s[0] : 1e-300;
  fl = q / m < first ? q / m : first;
  fl /= 10;
  fl = 1e-300 < fl ? fl : 1e-300;
  rx = buf, ry = rx + n, ax = ry + n, ay = ax + n;
  for (i = 0; i < n; ++i) {
    const double x = log10((double)(i + 1)), y = log10(s[i] < fl ? fl : s[i]);
    if (i < k) rx[nr] = x, ry[nr++] = y;
    else ax[na] = x, ay[na++] = y;
  }
  {
    const double lx[2] = {0, log10(m)}, ly[2] = {log10(q / m), log10(q)};
    CHECK(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_n(NULL, 0), ink, 1.4));
  }
  if (na) CHECK(datamunge_plot_points(p, ax, na, ay, na, datamunge_text_n(NULL, 0), slate, 3));
  if (nr) CHECK(datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_n(NULL, 0), red, 3.5));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Sorted p-values")));
  datamunge_text_snprintf(sub, sizeof sub, "red: %zu of %zu rejected at FDR %g; line p = iq/m", k, n, q);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("log10 rank")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("log10 p-value")));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), log10(fl) - 0.3, 0.6));
  st = DATAMUNGE_OK;
done:
  datamunge_free(s);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_plot_volcano(datamunge_plot_PlotBuilder* p, const double* effect, size_t n_effect,
                                             const double* pvalues, size_t n, double q, double min_effect) {
  static const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, ink = DATAMUNGE_STATS_PLOT_INK,
                                  light = DATAMUNGE_STATS_PLOT_LIGHT, slate = {100, 116, 139, 0.55};
  double *s, *buf = NULL, *rx, *ry, *gx, *gy, pmin = 1, ytop, cut;
  size_t i, k, nr = 0, ng = 0, hits = 0;
  datamunge_status st;
  char sub[192];
  DATAMUNGE_TRY(check_p(pvalues, n, "plot_volcano"));
  DATAMUNGE_TRY(check_q(q, "plot_volcano"));
  if (n_effect != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_volcano: one effect per p-value");
  for (i = 0; i < n; ++i)
    if (!isfinite(effect[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_volcano: effects must be finite");
  if (!(min_effect >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_volcano: min_effect must be nonnegative");
  s = sorted_copy(pvalues, n);
  buf = (double*)datamunge_alloc(4 * n * sizeof *buf);
  if (!s || !buf) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_volcano: out of memory");
    goto done;
  }
  k = bh_count(s, n, q);
  cut = k ? s[k - 1] : NAN;
  for (i = 0; i < n; ++i)
    if (pvalues[i] > 0) pmin = pvalues[i] < pmin ? pvalues[i] : pmin;
  ytop = -log10(pmin) * 1.05 + 0.5;
  rx = buf, ry = rx + n, gx = ry + n, gy = gx + n;
  for (i = 0; i < n; ++i) {
    const double y = pvalues[i] > 0 ? -log10(pvalues[i]) : ytop;
    const int hit = k && pvalues[i] <= cut && fabs(effect[i]) >= min_effect;
    hits += (size_t)hit;
    if (hit) rx[nr] = effect[i], ry[nr++] = y;
    else gx[ng] = effect[i], gy[ng++] = y;
  }
  if (k) CHECK(datamunge_plot_abline(p, -log10(cut), 0.0, ink, 1.0));
  if (min_effect > 0) {
    CHECK(datamunge_plot_abline_v(p, -min_effect, light, 1.0));
    CHECK(datamunge_plot_abline_v(p, min_effect, light, 1.0));
  }
  if (ng) CHECK(datamunge_plot_points(p, gx, ng, gy, ng, datamunge_text_n(NULL, 0), slate, 2.8));
  if (nr) CHECK(datamunge_plot_points(p, rx, nr, ry, nr, datamunge_text_n(NULL, 0), red, 3.2));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Volcano plot")));
  if (min_effect > 0)
    datamunge_text_snprintf(sub, sizeof sub, "%zu of %zu discoveries at FDR %g with |effect| \xe2\x89\xa5 %g", hits, n,
                            q, min_effect);
  else
    datamunge_text_snprintf(sub, sizeof sub, "%zu of %zu discoveries at FDR %g", hits, n, q);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Effect")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("\xe2\x88\x92log10 p-value")));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, ytop * 1.08));
  st = DATAMUNGE_OK;
done:
  datamunge_free(s);
  datamunge_free(buf);
  return st;
}
