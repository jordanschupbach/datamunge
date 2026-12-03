/** @file tolerance_plots.c
 *  @brief Statistical intervals plot (C port of tolerance_plots.cpp).
 */
#include <datamunge/stats/tolerance_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/tolerance_limits.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

typedef struct Row {
  char label[96];
  double lo, hi;
  datamunge_plot_RGB color;
  int ok;
} Row;

datamunge_status datamunge_stats_plot_statistical_intervals(datamunge_plot_PlotBuilder* p, const double* x, size_t n,
                                                           const datamunge_stats_IntervalPlotOptions* o) {
  static const datamunge_plot_RGB green = {22, 163, 74, 1.0}, orange = {217, 119, 6, 1.0};
  static const datamunge_plot_RGB sample_color = {100, 116, 139, 0.65};
  static const datamunge_plot_RGB red_line = {220, 38, 38, 0.6}, green_line = {22, 163, 74, 0.6};
  const datamunge_text empty = {"", 0};
  datamunge_stats_ToleranceInterval tol, np;
  Row rows[4];
  double nd, mean = 0, ss = 0, sd, t, lo, hi, span, pad;
  double* sy = NULL;
  double ty[5];
  char sample_label[64];
  datamunge_text tl[5];
  datamunge_text_buffer sub = {0};
  int pct, cov, digits;
  size_t i, k;
  datamunge_status st;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_statistical_intervals: need at least 3 observations");
  for (i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_statistical_intervals: observations must be finite");
  DATAMUNGE_TRY(datamunge_stats_normal_tolerance_interval(x, n, o->coverage, o->confidence,
                                                          DATAMUNGE_STATS_TOLERANCE_TWO_SIDED,
                                                          DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT, &tol));
  DATAMUNGE_TRY(datamunge_stats_nonparametric_tolerance_interval(x, n, o->coverage, o->confidence,
                                                                 DATAMUNGE_STATS_TOLERANCE_TWO_SIDED, &np));
  nd = (double)n;
  for (i = 0; i < n; ++i) mean += x[i] / nd;
  for (i = 0; i < n; ++i) ss += (x[i] - mean) * (x[i] - mean);
  sd = sqrt(ss / (nd - 1));
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(0.5 + o->confidence / 2, nd - 1, &t));
  pct = (int)lround(100 * o->confidence), cov = (int)lround(100 * o->coverage);
  datamunge_text_snprintf(rows[0].label, sizeof rows[0].label, "%d%% CI for the mean", pct);
  rows[0].lo = mean - t * sd / sqrt(nd), rows[0].hi = mean + t * sd / sqrt(nd), rows[0].color = kInk, rows[0].ok = 1;
  datamunge_text_snprintf(rows[1].label, sizeof rows[1].label, "%d%% prediction interval", pct);
  rows[1].lo = mean - t * sd * sqrt(1 + 1 / nd), rows[1].hi = mean + t * sd * sqrt(1 + 1 / nd);
  rows[1].color = kBlue, rows[1].ok = 1;
  datamunge_text_snprintf(rows[2].label, sizeof rows[2].label, "%d%%/%d%% normal tolerance", cov, pct);
  rows[2].lo = tol.lower, rows[2].hi = tol.upper, rows[2].color = green, rows[2].ok = 1;
  datamunge_text_snprintf(rows[3].label, sizeof rows[3].label, "%d%%/%d%% distribution-free", cov, pct);
  rows[3].lo = np.lower, rows[3].hi = np.upper, rows[3].color = orange;
  rows[3].ok = np.feasible && isfinite(np.lower) && isfinite(np.upper);
  lo = x[0], hi = x[0];
  for (i = 1; i < n; ++i) {
    if (x[i] < lo) lo = x[i];
    if (hi < x[i]) hi = x[i];
  }
  for (k = 0; k < 4; ++k)
    if (rows[k].ok) lo = rows[k].lo < lo ? rows[k].lo : lo, hi = hi < rows[k].hi ? rows[k].hi : hi;
  {
    const double vs[3] = {o->true_lower, o->true_upper, o->true_mean};
    for (k = 0; k < 3; ++k)
      if (isfinite(vs[k])) lo = vs[k] < lo ? vs[k] : lo, hi = hi < vs[k] ? vs[k] : hi;
  }
  span = hi - lo, pad = 0.12 * span;
  /* Decimals so that the limits show about three significant digits of the plotted range. */
  if (span > 0) {
    const int d = 2 - (int)floor(log10(span));
    digits = d < 0 ? 0 : (6 < d ? 6 : d);
  } else {
    digits = 2;
  }
  /* Sample strip at y = 5 with a deterministic jitter. */
  sy = (double*)datamunge_alloc(n * sizeof(double));
  if (!sy) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_statistical_intervals: out of memory");
  for (i = 0; i < n; ++i) sy[i] = 5.0 + 0.32 * (fmod(0.618034 * (double)i, 1.0) - 0.5);
  TRY_GOTO(datamunge_plot_points(p, x, n, sy, n, empty, sample_color, 3.5));
  ty[0] = 5.0;
  datamunge_text_snprintf(sample_label, sizeof sample_label, "sample (n = %zu)", n);
  tl[0] = datamunge_text_of(sample_label);
  for (k = 0; k < 4; ++k) {
    const Row* r = &rows[k];
    const double y = 4.0 - (double)k;
    char num[512];
    int len;
    ty[k + 1] = y, tl[k + 1] = datamunge_text_of(r->label);
    if (!r->ok) {
      TRY_GOTO(datamunge_plot_text(p, mean, y, datamunge_text_of("needs more data"), kGrey, 11, 0.5));
      continue;
    }
    {
      const double y0[2] = {y - 0.15, y - 0.15}, y1[2] = {y + 0.15, y + 0.15}, xs[2] = {r->lo, r->hi};
      TRY_GOTO(datamunge_plot_segments(p, &r->lo, 1, &y, 1, &r->hi, 1, &y, 1, r->color, 4.0));
      TRY_GOTO(datamunge_plot_segments(p, xs, 2, y0, 2, xs, 2, y1, 2, r->color, 2.0));
    }
    len = datamunge_text_snprintf(num, sizeof num, "%.*f", digits, r->lo);
    TRY_GOTO(datamunge_plot_text(p, r->lo, y + 0.3, datamunge_text_n(num, (size_t)len), r->color, 10, 0.5));
    len = datamunge_text_snprintf(num, sizeof num, "%.*f", digits, r->hi);
    TRY_GOTO(datamunge_plot_text(p, r->hi, y + 0.3, datamunge_text_n(num, (size_t)len), r->color, 10, 0.5));
  }
  {
    const double y5 = 5.0;
    TRY_GOTO(datamunge_plot_points(p, &mean, 1, &y5, 1, empty, kInk, 7));
  }
  datamunge_text_appendf(&sub, "mean %.4g, SD %.3g", mean, sd);
  if (isfinite(o->true_mean)) {
    TRY_GOTO(datamunge_plot_abline_v(p, o->true_mean, red_line, 1.2));
    datamunge_text_append(&sub, datamunge_text_of("; red: true mean"));
  }
  if (isfinite(o->true_lower) && isfinite(o->true_upper)) {
    TRY_GOTO(datamunge_plot_abline_v(p, o->true_lower, green_line, 1.2));
    TRY_GOTO(datamunge_plot_abline_v(p, o->true_upper, green_line, 1.2));
    datamunge_text_appendf(&sub, "; green: true central %d%%", cov);
  }
  if (sub.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_statistical_intervals: out of memory");
    goto done;
  }
  TRY_GOTO(datamunge_plot_y_ticks(p, ty, 5, tl, 5));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                   datamunge_text_of("Confidence, prediction and tolerance intervals")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(sub.data, sub.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, empty));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo - pad, hi + pad));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.4, 5.5));
  st = DATAMUNGE_OK;
done:
  datamunge_free(sy);
  datamunge_text_buffer_free(&sub);
  return st;
}
