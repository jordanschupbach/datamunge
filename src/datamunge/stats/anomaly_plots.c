/** @file anomaly_plots.c
 *  @brief Anomaly scores over the data and their distribution (C port of anomaly_plots.cpp).
 */
#include <datamunge/stats/anomaly_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_anomaly_scores: out of memory");
}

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

/** @brief format_value() into @p buffer (DATAMUNGE_PLOT_FORMAT_VALUE_SIZE bytes). */
static const char* fv(double value, int digits, char* buffer) {
  datamunge_plot_format_value(value, digits, buffer, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  return buffer;
}

/** @brief "x.y%" of a / b, or "n/a" when b is 0. */
static const char* pct(size_t a, size_t b, char* buffer, size_t size) {
  if (!b) return "n/a";
  datamunge_text_snprintf(buffer, size, "%.1f%%", 100.0 * (double)a / (double)b);
  return buffer;
}

datamunge_stats_AnomalyPlotOptions datamunge_stats_AnomalyPlotOptions_default(void) {
  datamunge_stats_AnomalyPlotOptions o;
  o.labels = NULL;
  o.n_labels = 0;
  o.x = NULL;
  o.n_x = 0;
  o.x_label = datamunge_text_of("case");
  o.score_label = datamunge_text_of("anomaly score");
  o.bins = 30;
  o.title = datamunge_text_of("Anomaly scores");
  return o;
}

/** @brief Density histogram of one group over the shared bins (all cases without labels). */
static void hist(const double* s, size_t n, const int* labels, int lab, int anomalous, double lo, double w,
                 size_t bins, double* c) {
  size_t i, b, total = 0;
  for (b = 0; b < bins; ++b) c[b] = 0.0;
  for (i = 0; i < n; ++i) {
    if (lab && (labels[i] != 0) != anomalous) continue;
    b = (size_t)floor((s[i] - lo) / w);
    ++c[bins - 1 < b ? bins - 1 : b], ++total;
  }
  for (b = 0; b < bins; ++b) c[b] = total ? c[b] / ((double)total * w) : 0.0;
}

datamunge_status datamunge_stats_plot_anomaly_scores(datamunge_plot_PlotBuilder* left,
                                                    datamunge_plot_PlotBuilder* right, const double* s, size_t n,
                                                    double thr, const datamunge_stats_AnomalyPlotOptions* options) {
  static const datamunge_plot_RGB line_grey = {148, 163, 184, 1.0}, ink = {17, 24, 39, 1.0},
                                  slate = {100, 116, 139, 1.0}, red = {220, 38, 38, 1.0},
                                  purple = {126, 34, 206, 1.0}, bar_normal = {100, 116, 139, 0.75},
                                  bar_anomalous = {220, 38, 38, 0.55};
  const datamunge_stats_AnomalyPlotOptions o = options ? *options : datamunge_stats_AnomalyPlotOptions_default();
  const int lab = o.n_labels != 0;
  double *x = NULL, *fx = NULL, *fy = NULL, *ax = NULL, *ay = NULL, *centres = NULL, *h0 = NULL, *h1 = NULL;
  double x0, x1, s0, s1, lo, hi, span, w, top = 0;
  size_t flagged = 0, tp = 0, pos = 0, normal = 0, fp = 0, nf = 0, na = 0, i, b;
  char v1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v3[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char p1[64], p2[64];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_anomaly_scores: no scores");
  if ((o.n_labels != 0 && o.n_labels != n) || (o.n_x != 0 && o.n_x != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_anomaly_scores: labels and x need one entry per score");
  if (o.bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_anomaly_scores: bins must be positive");
  if (!isfinite(thr)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_anomaly_scores: threshold must be finite");
  for (i = 0; i < n; ++i)
    if (!isfinite(s[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_anomaly_scores: scores must be finite");
  if (n > SIZE_MAX / sizeof(double) / 5 || o.bins > SIZE_MAX / sizeof(double) / 3) return no_memory();
  x = (double*)datamunge_alloc(5 * n * sizeof(double));
  centres = (double*)datamunge_alloc(3 * o.bins * sizeof(double));
  if (!x || !centres) {
    st = no_memory();
    goto done;
  }
  fx = x + n, fy = fx + n, ax = fy + n, ay = ax + n;
  h0 = centres + o.bins, h1 = h0 + o.bins;
  for (i = 0; i < n; ++i) x[i] = o.n_x ? o.x[i] : (double)i;
  /* std::ranges::minmax: the first smallest and the last largest. */
  x0 = x1 = x[0], s0 = s1 = s[0];
  for (i = 1; i < n; ++i) {
    if (x[i] < x0) x0 = x[i];
    if (!(x[i] < x1)) x1 = x[i];
    if (s[i] < s0) s0 = s[i];
    if (!(s[i] < s1)) s1 = s[i];
  }
  lo = thr < s0 ? thr : s0, hi = s1 < thr ? thr : s1;
  span = hi - lo > 0 ? hi - lo : 1.0;
  for (i = 0; i < n; ++i) {
    const int f = s[i] > thr, a = lab && o.labels[i] != 0;
    flagged += (size_t)f, pos += (size_t)a, normal += (size_t)(lab && !a), tp += (size_t)(f && a),
        fp += (size_t)(f && lab && !a);
    if (f) fx[nf] = x[i], fy[nf] = s[i], ++nf;
    if (a) ax[na] = x[i], ay[na] = s[i], ++na;
  }
  TRY_GOTO(datamunge_plot_line(left, x, n, s, n, datamunge_text_of(""), line_grey, 1.0));
  /* Known anomalies as larger dark dots underneath, so they show as a dark ring. */
  if (lab && na) TRY_GOTO(datamunge_plot_points(left, ax, na, ay, na, datamunge_text_of("known anomaly"), ink, 7.0));
  TRY_GOTO(datamunge_plot_points(left, x, n, s, n, datamunge_text_of("score"), slate, 3.0));
  if (nf) TRY_GOTO(datamunge_plot_points(left, fx, nf, fy, nf, datamunge_text_of("flagged"), red, 4.0));
  {
    const double tx[2] = {x0, x1}, ty[2] = {thr, thr};
    TRY_GOTO(datamunge_plot_line(left, tx, 2, ty, 2, datamunge_text_of("threshold"), purple, 1.8));
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(left), lo - 0.05 * span, hi + 0.35 * span));
  if (lab)
    TRY_GOTO(set_textf(left, DATAMUNGE_PLOT_SUBTITLE, "%zu of %zu above the threshold %s; precision %s, recall %s",
                       flagged, n, fv(thr, 4, v1),
                       flagged ? fv((double)tp / (double)flagged, 3, v2) : "n/a",
                       pos ? fv((double)tp / (double)pos, 3, v3) : "n/a"));
  else
    TRY_GOTO(set_textf(left, DATAMUNGE_PLOT_SUBTITLE, "%zu of %zu above the threshold %s", flagged, n, fv(thr, 4, v1)));
  TRY_GOTO(datamunge_plot_set_text(left, DATAMUNGE_PLOT_TITLE, o.title));
  TRY_GOTO(datamunge_plot_set_text(left, DATAMUNGE_PLOT_X_LABEL, o.x_label));
  TRY_GOTO(datamunge_plot_set_text(left, DATAMUNGE_PLOT_Y_LABEL, o.score_label));

  /* Shared bins over [lo, hi]; each group's bars are densities. */
  w = span / (double)o.bins;
  for (b = 0; b < o.bins; ++b) centres[b] = lo + ((double)b + 0.5) * w;
  hist(s, n, o.labels, lab, 0, lo, w, o.bins, h0);
  {
    double m = h0[0];
    for (b = 1; b < o.bins; ++b) m = m < h0[b] ? h0[b] : m;
    top = top < m ? m : top;
  }
  TRY_GOTO(datamunge_plot_bars(right, centres, o.bins, h0, o.bins, datamunge_text_of(lab ? "normal" : "all cases"),
                               bar_normal, w));
  if (lab && pos) {
    double m;
    hist(s, n, o.labels, lab, 1, lo, w, o.bins, h1);
    m = h1[0];
    for (b = 1; b < o.bins; ++b) m = m < h1[b] ? h1[b] : m;
    top = top < m ? m : top;
    TRY_GOTO(datamunge_plot_bars(right, centres, o.bins, h1, o.bins, datamunge_text_of("known anomaly"), bar_anomalous,
                                 w));
  }
  {
    const double tx[2] = {thr, thr}, ty[2] = {0.0, top * 1.05};
    TRY_GOTO(datamunge_plot_line(right, tx, 2, ty, 2, datamunge_text_of("threshold"), purple, 1.8));
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(right), 0.0, top * 1.4));
  TRY_GOTO(datamunge_plot_set_text(right, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Score distribution")));
  if (lab)
    TRY_GOTO(set_textf(right, DATAMUNGE_PLOT_SUBTITLE, "above the threshold: %s of normal, %s of anomalous cases",
                       pct(fp, normal, p1, sizeof p1), pct(tp, pos, p2, sizeof p2)));
  else
    TRY_GOTO(set_textf(right, DATAMUNGE_PLOT_SUBTITLE, "threshold at the %s point of the scores",
                       pct(n - flagged, n, p1, sizeof p1)));
  TRY_GOTO(datamunge_plot_set_text(right, DATAMUNGE_PLOT_X_LABEL, o.score_label));
  TRY_GOTO(datamunge_plot_set_text(right, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("density")));
done:
  datamunge_free(x);
  datamunge_free(centres);
  return st;
}
