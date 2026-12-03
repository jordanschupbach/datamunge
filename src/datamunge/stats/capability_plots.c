/** @file capability_plots.c
 *  @brief Process-capability histogram and index display (C port of capability_plots.cpp).
 */
#include <datamunge/stats/capability_plots.h>

#include <datamunge/base/alloc.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kRed = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kLight = {156, 163, 175, 0.8};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_process_capability: out of memory");
}

/** Stable merge sort of doubles by <. */
static void merge_sort(double* a, double* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) tmp[k++] = a[r] < a[l] ? a[r++] : a[l++];
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof(double));
  }
}

static double quantile(const double* sorted, size_t size, double p) {
  const double n = (double)size;
  const double h = (n - 1) * p;
  const size_t i = (size_t)floor(h);
  const size_t j = i + 1 < size - 1 ? i + 1 : size - 1;
  return sorted[i] + (h - (double)i) * (sorted[j] - sorted[i]);
}

static double pdf(double x, double m, double s) {
  return exp(-0.5 * (x - m) * (x - m) / (s * s)) / (s * sqrt(2 * 3.141592653589793));
}

static datamunge_status set_text_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                        datamunge_text_buffer* b) {
  if (b->failed) return no_memory();
  return datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
}

datamunge_status datamunge_stats_plot_process_capability(datamunge_plot_PlotBuilder* h,
                                                        datamunge_plot_PlotBuilder* ip, const double* values,
                                                        const size_t* group_sizes, size_t group_count,
                                                        const datamunge_stats_CapabilityOptions* options,
                                                        datamunge_text x_label, double benchmark) {
  static const datamunge_plot_RGB bar = {191, 219, 254, 1.0};
  static const char* const names[5] = {"Cp", "Cpk", "Pp", "Ppk", "Cpm"};
  const int has_l = isfinite(options->lsl), has_u = isfinite(options->usl);
  const datamunge_text empty = {"", 0};
  datamunge_stats_ProcessCapability c;
  size_t total = 0, i, bins, b, row = 0;
  double *sorted = NULL, *tmp = NULL, *count = NULL, *grid = NULL, *fw = NULL, *fo = NULL, *x0 = NULL;
  double dmin, dmax, lo, hi, pad, n, width, top = 0, label_y, xlo, xhi, ipad;
  double pos[5];
  datamunge_text lab[5];
  datamunge_text_buffer t = {0};
  datamunge_status st;
  char num[64];
  if (!has_l && !has_u)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_process_capability: need at least one specification limit");
  DATAMUNGE_TRY(datamunge_stats_process_capability(values, group_sizes, group_count, options, &c));
  for (i = 0; i < group_count; ++i) total += group_sizes[i];
  if (total == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_process_capability: no measurements");
  dmin = values[0], dmax = values[0];
  for (i = 1; i < total; ++i) {
    if (values[i] < dmin) dmin = values[i];
    if (dmax < values[i]) dmax = values[i];
  }
  {
    const double a = c.mean - 4 * c.sigma_overall, e = c.mean + 4 * c.sigma_overall;
    lo = a < dmin ? a : dmin;
    hi = dmax < e ? e : dmax;
  }
  if (has_l) lo = options->lsl < lo ? options->lsl : lo;
  if (has_u) hi = hi < options->usl ? options->usl : hi;
  pad = 0.05 * (hi - lo);
  lo -= pad, hi += pad;
  /* Freedman-Diaconis bins over the data range. */
  sorted = (double*)datamunge_alloc(total * sizeof(double));
  tmp = (double*)datamunge_alloc(total * sizeof(double));
  grid = (double*)datamunge_alloc(4 * 400 * sizeof(double));
  if (!sorted || !tmp || !grid) {
    st = no_memory();
    goto done;
  }
  fw = grid + 400, fo = grid + 800, x0 = grid + 1200;
  memcpy(sorted, values, total * sizeof(double));
  merge_sort(sorted, tmp, total);
  n = (double)total;
  width = 2 * (quantile(sorted, total, 0.75) - quantile(sorted, total, 0.25)) / cbrt(n);
  if (!(width > 0)) width = (dmax - dmin > 0 ? dmax - dmin : 1.0) / 10;
  {
    const double nb = ceil((dmax - dmin) / width);
    bins = (size_t)(1.0 < nb ? nb : 1.0);
  }
  width = (dmax - dmin > 0 ? dmax - dmin : 1.0) / (double)bins;
  count = (double*)datamunge_alloc(bins * sizeof(double));
  if (!count) {
    st = no_memory();
    goto done;
  }
  for (b = 0; b < bins; ++b) count[b] = 0.0;
  for (i = 0; i < total; ++i) {
    const size_t k = (size_t)((values[i] - dmin) / width);
    count[bins - 1 < k ? bins - 1 : k] += 1;
  }
  for (b = 0; b < bins; ++b) {
    const double a = dmin + width * (double)b, e = a + width, d = count[b] / (n * width);
    if (d > 0) {
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, d, d};
      TRY_GOTO(datamunge_plot_polygon(h, px, 4, py, 4, bar, true));
    }
    top = top < d ? d : top;
  }
  datamunge_stats_detail_linspace(lo, hi, 400, grid);
  for (i = 0; i < 400; ++i) fw[i] = pdf(grid[i], c.mean, c.sigma_within), fo[i] = pdf(grid[i], c.mean, c.sigma_overall);
  {
    double mw = fw[0], mo = fo[0];
    for (i = 1; i < 400; ++i) {
      if (mw < fw[i]) mw = fw[i];
      if (mo < fo[i]) mo = fo[i];
    }
    top = top < mw ? mw : top;
    top = top < mo ? mo : top;
  }
  TRY_GOTO(datamunge_plot_line(h, grid, 400, fo, 400, datamunge_text_of("normal, overall SD"), kInk, 2.0));
  {
    /* Dashes: every other grid interval of the within-SD curve. */
    double *sx0 = x0, sx1[200], sy0[200], sy1[200];
    size_t k, m = 0;
    for (k = 0; k + 1 < 400; k += 2) sx0[m] = grid[k], sy0[m] = fw[k], sx1[m] = grid[k + 1], sy1[m] = fw[k + 1], ++m;
    TRY_GOTO(datamunge_plot_segments(h, sx0, m, sy0, m, sx1, m, sy1, m, kBlue, 2.0));
  }
  label_y = 1.12 * top;
  if (has_l) {
    TRY_GOTO(datamunge_plot_abline_v(h, options->lsl, kRed, 1.8));
    TRY_GOTO(datamunge_plot_text(h, options->lsl, label_y, datamunge_text_of("LSL"), kRed, 12, 0.5));
  }
  if (has_u) {
    TRY_GOTO(datamunge_plot_abline_v(h, options->usl, kRed, 1.8));
    TRY_GOTO(datamunge_plot_text(h, options->usl, label_y, datamunge_text_of("USL"), kRed, 12, 0.5));
  }
  if (isfinite(options->target) || (has_l && has_u)) {
    const double tv = isfinite(options->target) ? options->target : (options->lsl + options->usl) / 2;
    TRY_GOTO(datamunge_plot_abline_v(h, tv, kGrey, 1.0));
    TRY_GOTO(datamunge_plot_text(h, tv, label_y, datamunge_text_of("target"), kGrey, 11, 0.5));
  }
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Process capability")));
  datamunge_text_appendf(&t, "n = %zu; ppm outside: observed %.3g, expected %.3g; blue dashed: within SD", c.n,
                         c.observed_ppm, c.expected_ppm_overall);
  TRY_GOTO(set_text_buffer(h, DATAMUNGE_PLOT_SUBTITLE, &t));
  datamunge_text_buffer_free(&t);
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_X_LABEL, x_label.size ? x_label : datamunge_text_of("Measurement")));
  TRY_GOTO(datamunge_plot_set_text(h, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Density")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(h), lo, hi));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(h), 0, 1.22 * top));
  /* Index panel. */
  {
    const datamunge_stats_CapabilityIndex* items[5] = {&c.cp, &c.cpk, &c.pp, &c.ppk, &c.cpm};
    size_t k;
    xlo = benchmark, xhi = benchmark;
    for (k = 0; k < 5; ++k) {
      const datamunge_stats_CapabilityIndex* it = items[k];
      double y;
      int below;
      datamunge_plot_RGB col;
      int len;
      if (!isfinite(it->value)) continue;
      y = -(double)(row++);
      below = isfinite(it->lower) && it->lower < benchmark;
      col = it->value < benchmark ? kRed : below ? kGrey : kBlue;
      if (isfinite(it->lower) && isfinite(it->upper)) {
        TRY_GOTO(datamunge_plot_segments(ip, &it->lower, 1, &y, 1, &it->upper, 1, &y, 1, col, 2.4));
        xlo = it->lower < xlo ? it->lower : xlo;
        xhi = xhi < it->upper ? it->upper : xhi;
      }
      TRY_GOTO(datamunge_plot_points(ip, &it->value, 1, &y, 1, empty, col, 6));
      len = datamunge_text_snprintf(num, sizeof num, "%.2f", it->value);
      TRY_GOTO(datamunge_plot_text(ip, it->value, y + 0.28, datamunge_text_n(num, (size_t)len), kInk, 11, 0.5));
      xlo = it->value < xlo ? it->value : xlo;
      xhi = xhi < it->value ? it->value : xhi;
      /* Inserted at the front: the tick lists run bottom-up. */
      memmove(pos + 1, pos, (row - 1) * sizeof(double));
      memmove(lab + 1, lab, (row - 1) * sizeof(datamunge_text));
      pos[0] = y, lab[0] = datamunge_text_of(names[k]);
    }
  }
  ipad = 0.08 * (xhi - xlo + 0.1);
  TRY_GOTO(datamunge_plot_abline_v(ip, benchmark, kRed, 1.2));
  TRY_GOTO(datamunge_plot_abline_v(ip, 1.0, kLight, 1.0));
  TRY_GOTO(datamunge_plot_y_ticks(ip, pos, row, lab, row));
  TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Capability indices")));
  datamunge_text_appendf(&t, "%.0f%% intervals against %g: blue above, grey straddling, red below",
                         100 * options->confidence, benchmark);
  TRY_GOTO(set_text_buffer(ip, DATAMUNGE_PLOT_SUBTITLE, &t));
  TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Index")));
  TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(ip), xlo - ipad, xhi + ipad));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(ip), -(double)row + 0.4, 0.7));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(sorted);
  datamunge_free(tmp);
  datamunge_free(count);
  datamunge_free(grid);
  return st;
}
