/** @file multiple_comparison_plots.c
 *  @brief Simultaneous-interval plots for multiple comparisons (multiple_comparison_plots.h).
 */
#include <datamunge/stats/multiple_comparison_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/ranking.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static const char k_oom[] = "multiple comparison plot: out of memory";

/** @brief Allocates @p count elements of @p size bytes (one byte for zero; NULL on overflow). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

datamunge_status datamunge_stats_plot_simultaneous_intervals(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_stats_SimultaneousInterval* intervals,
                                                             size_t n, double confidence, datamunge_text title,
                                                             datamunge_text x_label) {
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK, red = DATAMUNGE_STATS_PLOT_RED,
                           grey = DATAMUNGE_STATS_PLOT_GREY;
  const datamunge_text empty = {NULL, 0};
  double lo = 0, hi = 0, pad, xlo, xhi, alpha, width;
  double *sx, *sy, *gx, *gy;
  datamunge_text* labels;
  size_t k, excluded = 0, longest = 0, ns = 0, ng = 0;
  char subtitle[160];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_simultaneous_intervals: no intervals");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_simultaneous_intervals: confidence must lie in (0, 1)");
  for (k = 0; k < n; ++k) {
    const datamunge_stats_SimultaneousInterval* c = &intervals[k];
    if (isnan(c->estimate)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_simultaneous_intervals: NaN estimate");
    lo = c->estimate < lo ? c->estimate : lo;
    hi = hi < c->estimate ? c->estimate : hi;
    if (isfinite(c->lower)) lo = c->lower < lo ? c->lower : lo;
    if (isfinite(c->upper)) hi = hi < c->upper ? c->upper : hi;
  }
  pad = 0.08 * (hi - lo > 0 ? hi - lo : 1.0);
  xlo = lo - pad;
  xhi = hi + pad;
  sx = (double*)alloc_array(n, 4 * sizeof *sx);
  labels = (datamunge_text*)alloc_array(n, sizeof *labels);
  if (!sx || !labels || n > SIZE_MAX / 4) {
    datamunge_free(sx);
    datamunge_free(labels);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  sy = sx + n, gx = sy + n, gy = gx + n;
  st = datamunge_plot_abline_v(p, 0, ink, 1.2);
  alpha = 1 - confidence;
  for (k = 0; st == DATAMUNGE_OK && k < n; ++k) {
    const datamunge_stats_SimultaneousInterval* c = &intervals[k];
    const double y = (double)(n - 1 - k), y0 = y - 0.12, y1 = y + 0.12;
    const int sig = c->p_adjusted < alpha;
    const datamunge_plot_RGB col = sig ? red : grey;
    const double a = isfinite(c->lower) ? c->lower : xlo, b = isfinite(c->upper) ? c->upper : xhi;
    excluded += (size_t)sig;
    st = datamunge_plot_segments(p, &a, 1, &y, 1, &b, 1, &y, 1, col, 2.5);
    if (st == DATAMUNGE_OK && isfinite(c->lower)) st = datamunge_plot_segments(p, &a, 1, &y0, 1, &a, 1, &y1, 1, col, 2.5);
    if (st == DATAMUNGE_OK && isfinite(c->upper)) st = datamunge_plot_segments(p, &b, 1, &y0, 1, &b, 1, &y1, 1, col, 2.5);
    if (sig) {
      sx[ns] = c->estimate, sy[ns] = y, ++ns;
    } else {
      gx[ng] = c->estimate, gy[ng] = y, ++ng;
    }
    labels[n - 1 - k] = c->label;
    longest = longest < c->label.size ? c->label.size : longest;
  }
  if (st == DATAMUNGE_OK && ns) st = datamunge_plot_points(p, sx, ns, sy, ns, empty, red, 5);
  if (st == DATAMUNGE_OK && ng) st = datamunge_plot_points(p, gx, ng, gy, ng, empty, grey, 5);
  if (st == DATAMUNGE_OK) st = datamunge_plot_y_tick_labels(p, labels, n);
  datamunge_free(sx);
  datamunge_free(labels);
  DATAMUNGE_TRY(st);
  width = 7.0 * (double)longest + 30.0;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), 90.0 < width ? width : 90.0, 24,
                                                        72, 72));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_text_snprintf(subtitle, sizeof subtitle, "red: %zu of %zu exclude 0 (%g%% family-wise)", excluded, n,
                          100 * confidence);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, empty));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), xlo, xhi));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.6, (double)n - 0.4 + 0.5);
}

/** @brief Owned labels "<name i> - <name j>" of a family (one buffer). */
typedef struct Labels {
  datamunge_stats_SimultaneousInterval* rows; /**< Intervals whose labels point into @c text. */
  char* text;                                 /**< Label characters. */
} Labels;

/** @brief Name @p i: names[i], or its 1-based number when there are no names. */
static datamunge_status name_of(const datamunge_text* names, size_t nnames, size_t i, const char* who, char* number,
                                datamunge_text* out) {
  if (nnames == 0) {
    datamunge_text_snprintf(number, 24, "%zu", i + 1);
    *out = datamunge_text_of(number);
    return DATAMUNGE_OK;
  }
  if (i >= nnames) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: too few names", who);
  *out = names[i];
  return DATAMUNGE_OK;
}

/** @brief Builds @p n intervals labelled "<first[k]> - <second[k]>". */
static datamunge_status make_labels(const size_t* first, const size_t* second, size_t n, const datamunge_text* names,
                                    size_t nnames, const char* who, Labels* out) {
  char a_number[24], b_number[24];
  datamunge_text a = {0}, b = {0};
  size_t k, total = 0, at = 0;
  out->rows = NULL, out->text = NULL;
  for (k = 0; k < n; ++k) {
    DATAMUNGE_TRY(name_of(names, nnames, first[k], who, a_number, &a));
    DATAMUNGE_TRY(name_of(names, nnames, second[k], who, b_number, &b));
    if (a.size > SIZE_MAX / 4 - total || b.size > SIZE_MAX / 4 - total - a.size)
      return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    total += a.size + b.size + 3;
  }
  out->rows = (datamunge_stats_SimultaneousInterval*)alloc_array(n, sizeof *out->rows);
  out->text = (char*)alloc_array(total, 1);
  if (!out->rows || !out->text) {
    datamunge_free(out->rows);
    datamunge_free(out->text);
    out->rows = NULL, out->text = NULL;
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  for (k = 0; k < n; ++k) {
    char* start = out->text + at;
    name_of(names, nnames, first[k], who, a_number, &a);
    name_of(names, nnames, second[k], who, b_number, &b);
    if (a.size) memcpy(out->text + at, a.data, a.size);
    at += a.size;
    memcpy(out->text + at, " - ", 3);
    at += 3;
    if (b.size) memcpy(out->text + at, b.data, b.size);
    at += b.size;
    out->rows[k].label.data = start;
    out->rows[k].label.size = a.size + b.size + 3;
  }
  return DATAMUNGE_OK;
}

/** @brief Releases labels. */
static void free_labels(Labels* l) {
  datamunge_free(l->rows);
  datamunge_free(l->text);
}

/** @brief Index pairs of a family. */
static datamunge_status pairs(size_t n, size_t** first, size_t** second) {
  *first = (size_t*)alloc_array(n, sizeof **first);
  *second = (size_t*)alloc_array(n, sizeof **second);
  if (*first && *second) return DATAMUNGE_OK;
  datamunge_free(*first);
  datamunge_free(*second);
  return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
}

datamunge_status datamunge_stats_plot_dunnett(datamunge_plot_PlotBuilder* p,
                                             const datamunge_stats_DunnettComparison* comparisons, size_t n,
                                             const datamunge_text* names, size_t nnames, size_t control,
                                             double confidence) {
  size_t *first, *second, k;
  Labels l;
  datamunge_status st;
  DATAMUNGE_TRY(pairs(n, &first, &second));
  for (k = 0; k < n; ++k) first[k] = comparisons[k].treatment, second[k] = control;
  st = make_labels(first, second, n, names, nnames, "plot_dunnett", &l);
  datamunge_free(first);
  datamunge_free(second);
  DATAMUNGE_TRY(st);
  for (k = 0; k < n; ++k) {
    l.rows[k].estimate = comparisons[k].estimate;
    l.rows[k].lower = comparisons[k].conf_low;
    l.rows[k].upper = comparisons[k].conf_high;
    l.rows[k].p_adjusted = comparisons[k].p_value;
  }
  st = datamunge_stats_plot_simultaneous_intervals(p, l.rows, n, confidence,
                                                   datamunge_text_of("Dunnett comparisons with control"),
                                                   datamunge_text_of("Difference in means"));
  free_labels(&l);
  return st;
}

datamunge_status datamunge_stats_plot_games_howell(datamunge_plot_PlotBuilder* p,
                                                  const datamunge_stats_GamesHowellComparison* comparisons, size_t n,
                                                  const datamunge_text* names, size_t nnames, double confidence) {
  size_t *first, *second, k;
  Labels l;
  datamunge_status st;
  DATAMUNGE_TRY(pairs(n, &first, &second));
  for (k = 0; k < n; ++k) first[k] = comparisons[k].group1, second[k] = comparisons[k].group2;
  st = make_labels(first, second, n, names, nnames, "plot_games_howell", &l);
  datamunge_free(first);
  datamunge_free(second);
  DATAMUNGE_TRY(st);
  for (k = 0; k < n; ++k) {
    l.rows[k].estimate = comparisons[k].difference;
    l.rows[k].lower = comparisons[k].lower;
    l.rows[k].upper = comparisons[k].upper;
    l.rows[k].p_adjusted = comparisons[k].p_adjusted;
  }
  st = datamunge_stats_plot_simultaneous_intervals(p, l.rows, n, confidence,
                                                   datamunge_text_of("Games-Howell comparisons"),
                                                   datamunge_text_of("Difference in means"));
  free_labels(&l);
  return st;
}

datamunge_status datamunge_stats_plot_dunn(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                          const size_t* group_sizes, size_t k, const datamunge_text* names,
                                          size_t nnames, double confidence, datamunge_stats_PAdjustMethod adjustment) {
  datamunge_stats_DunnComparison* tests = NULL;
  size_t m = 0, i, *first = NULL, *second = NULL;
  double t = 0, s2, nd, md, z = 0;
  Labels l = {NULL, NULL};
  char subtitle[160];
  datamunge_status st;
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dunn: confidence must lie in (0, 1)");
  DATAMUNGE_TRY(datamunge_stats_dunn_test(values, n, group_sizes, k, adjustment, &tests, &m));
  /* Tie correction of the pooled rank variance. */
  nd = (double)n;
  st = datamunge_stats_tie_correction_sum(values, n, &t);
  if (st != DATAMUNGE_OK) goto done;
  s2 = nd * (nd + 1) / 12 - t / (12 * (nd - 1));
  md = (double)m;
  st = datamunge_random_normal_quantile(1 - (1 - confidence) / (2 * md), 0.0, 1.0, &z);
  if (st != DATAMUNGE_OK) goto done;
  st = pairs(m, &first, &second);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < m; ++i) first[i] = tests[i].group1, second[i] = tests[i].group2;
  st = make_labels(first, second, m, names, nnames, "plot_dunn", &l);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < m; ++i) {
    const datamunge_stats_DunnComparison* c = &tests[i];
    const double se = sqrt(s2 * (1.0 / (double)group_sizes[c->group1] + 1.0 / (double)group_sizes[c->group2]));
    l.rows[i].estimate = c->rank_difference;
    l.rows[i].lower = c->rank_difference - z * se;
    l.rows[i].upper = c->rank_difference + z * se;
    l.rows[i].p_adjusted = c->p_adjusted;
  }
  st = datamunge_stats_plot_simultaneous_intervals(p, l.rows, m, confidence,
                                                   datamunge_text_of("Dunn rank comparisons"),
                                                   datamunge_text_of("Difference in mean ranks"));
  if (st != DATAMUNGE_OK) goto done;
  datamunge_text_snprintf(subtitle, sizeof subtitle, "red: adjusted p < %g; %g%% Bonferroni intervals", 1 - confidence,
                          100 * confidence);
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
done:
  datamunge_free(tests);
  datamunge_free(first);
  datamunge_free(second);
  free_labels(&l);
  return st;
}
