/** @file group_comparison_plots.c
 *  @brief Pairwise group tests and the group comparison plot (C port of
 *         group_comparison_plots.cpp).
 */
#include <datamunge/stats/group_comparison_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/t_test.h>
#include <datamunge/stats/wilcoxon_test.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};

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

static double quantile7(const double* sorted, size_t n, double p) {
  const double h = ((double)n - 1) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = n - 1 < lo + 1 ? n - 1 : lo + 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

static datamunge_status median_of(const double* v, size_t n, double* out) {
  double* w = (double*)datamunge_alloc(2 * (n ? n : 1) * sizeof(double));
  if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, "pairwise_group_tests: out of memory");
  memcpy(w, v, n * sizeof(double));
  merge_sort(w, w + n, n);
  *out = quantile7(w, n, 0.5);
  datamunge_free(w);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pairwise_group_tests(const double* const* groups, const size_t* sizes, size_t k,
                                                     datamunge_stats_PairwiseTest test,
                                                     datamunge_stats_PAdjustMethod adjust,
                                                     datamunge_stats_GroupPairTest** out, size_t* n_out) {
  datamunge_stats_GroupPairTest* r = NULL;
  datamunge_stats_HypothesisTestResult h = datamunge_stats_HypothesisTestResult_init();
  double* p = NULL;
  size_t i, j, m = 0, total;
  datamunge_status st;
  *out = NULL, *n_out = 0;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pairwise_group_tests: need at least two groups");
  total = k * (k - 1) / 2;
  r = (datamunge_stats_GroupPairTest*)datamunge_alloc(total * sizeof *r);
  p = (double*)datamunge_alloc(total * sizeof(double));
  if (!r || !p) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "pairwise_group_tests: out of memory");
    goto done;
  }
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j) {
      datamunge_stats_GroupPairTest t;
      memset(&t, 0, sizeof t);
      t.first = i, t.second = j;
      if (test == DATAMUNGE_STATS_PAIRWISE_WELCH) {
        TRY_GOTO(datamunge_stats_t_test_two_sample(groups[j], sizes[j], groups[i], sizes[i], 0,
                                                   DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &h));
        t.estimate = h.estimate1 - h.estimate2;
      } else {
        double mj = 0, mi = 0;
        TRY_GOTO(datamunge_stats_wilcoxon_rank_sum_test(groups[j], sizes[j], groups[i], sizes[i],
                                                        DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &h));
        TRY_GOTO(median_of(groups[j], sizes[j], &mj));
        TRY_GOTO(median_of(groups[i], sizes[i], &mi));
        t.estimate = mj - mi;
      }
      t.statistic = h.statistic, t.p_value = h.p_value;
      datamunge_stats_HypothesisTestResult_clear(&h);
      p[m] = t.p_value;
      r[m++] = t;
    }
  {
    double* adj = (double*)datamunge_alloc(total * sizeof(double));
    if (!adj) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "pairwise_group_tests: out of memory");
      goto done;
    }
    st = datamunge_stats_p_adjust(p, m, adjust, adj);
    if (st == DATAMUNGE_OK)
      for (i = 0; i < m; ++i) r[i].p_adjusted = adj[i];
    datamunge_free(adj);
    if (st != DATAMUNGE_OK) goto done;
  }
  *out = r, *n_out = m;
  r = NULL;
  st = DATAMUNGE_OK;
done:
  datamunge_stats_HypothesisTestResult_clear(&h);
  datamunge_free(r);
  datamunge_free(p);
  return st;
}

static const char* adjust_name(datamunge_stats_PAdjustMethod m) {
  switch (m) {
    case DATAMUNGE_STATS_P_ADJUST_BONFERRONI: return "Bonferroni";
    case DATAMUNGE_STATS_P_ADJUST_HOLM: return "Holm";
    case DATAMUNGE_STATS_P_ADJUST_HOCHBERG: return "Hochberg";
    case DATAMUNGE_STATS_P_ADJUST_HOMMEL: return "Hommel";
    case DATAMUNGE_STATS_P_ADJUST_BH: return "Benjamini-Hochberg";
    case DATAMUNGE_STATS_P_ADJUST_BY: return "Benjamini-Yekutieli";
    case DATAMUNGE_STATS_P_ADJUST_NONE: return "unadjusted";
  }
  return "";
}

/** Stable merge sort of bracket indices by span. */
static void sort_by_span(size_t* a, size_t* tmp, size_t n, const datamunge_stats_GroupPairTest* t) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end)
        tmp[k++] = (t[a[r]].second - t[a[r]].first) < (t[a[l]].second - t[a[l]].first) ? a[r++] : a[l++];
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof(size_t));
  }
}

/** Draws one group's box or raincloud and its jittered points; widens lo/hi by the cloud. */
static datamunge_status draw_group(datamunge_plot_PlotBuilder* p, const double* values, size_t ns, double x, int rain,
                                   datamunge_random_Source* src, double* lo, double* hi) {
  static const datamunge_plot_RGB box = {147, 197, 253, 1.0}, cloud = {37, 99, 235, 0.35}, dot = {17, 24, 39, 0.55};
  const datamunge_text empty = {"", 0};
  enum { grid = 120 };
  double *s = NULL, *jx = NULL, q1, q2, q3, iqr, wl, wh;
  size_t i;
  datamunge_status st;
  s = (double*)datamunge_alloc(2 * ns * sizeof(double));
  jx = (double*)datamunge_alloc((ns > 2 * grid ? ns : 2 * grid) * 2 * sizeof(double));
  if (!s || !jx) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_comparison: out of memory");
    goto done;
  }
  memcpy(s, values, ns * sizeof(double));
  merge_sort(s, s + ns, ns);
  q1 = quantile7(s, ns, 0.25), q2 = quantile7(s, ns, 0.5), q3 = quantile7(s, ns, 0.75), iqr = q3 - q1;
  wl = s[ns - 1], wh = s[0];
  for (i = 0; i < ns; ++i) {
    const double v = s[i];
    if (v >= q1 - 1.5 * iqr) wl = v < wl ? v : wl;
    if (v <= q3 + 1.5 * iqr) wh = wh < v ? v : wh;
  }
  if (rain) {
    /* Half density with Silverman's bandwidth, scaled to a maximum half-width of 0.35. */
    const double n = (double)ns;
    double m = 0, var = 0, sd, alt, a, h, top = 0, gy[grid], dens[grid], *px = jx, *py = jx + 2 * grid;
    size_t first = 0, last = grid - 1, g, c = 0;
    for (i = 0; i < ns; ++i) m += s[i] / n;
    for (i = 0; i < ns; ++i) var += (s[i] - m) * (s[i] - m) / (1.0 < n - 1 ? n - 1 : 1.0);
    sd = sqrt(var);
    alt = iqr / 1.34 > 0 ? iqr / 1.34 : sd;
    a = 0.9 * (alt < sd ? alt : sd) * pow(n, -0.2);
    h = 1e-12 < a ? a : 1e-12;
    datamunge_stats_detail_linspace(s[0] - 2 * h, s[ns - 1] + 2 * h, grid, gy);
    for (g = 0; g < grid; ++g) {
      double d = 0;
      for (i = 0; i < ns; ++i) d += exp(-0.5 * (gy[g] - s[i]) * (gy[g] - s[i]) / (h * h));
      dens[g] = d, top = top < d ? d : top;
    }
    /* Trim the tails where the density is below 1% of its peak. */
    while (first < last && dens[first] < 0.01 * top) ++first;
    while (last > first && dens[last] < 0.01 * top) --last;
    for (g = first; g <= last; ++g) px[c] = x + 0.12 + 0.35 * dens[g] / top, py[c] = gy[g], ++c;
    for (g = last + 1; g-- > first;) px[c] = x + 0.12, py[c] = gy[g], ++c;
    TRY_GOTO(datamunge_plot_polygon(p, px, c, py, c, cloud, true));
    *lo = gy[first] < *lo ? gy[first] : *lo;
    *hi = *hi < gy[last] ? gy[last] : *hi;
    TRY_GOTO(datamunge_plot_box(p, x, wl, q1, q2, q3, wh, NULL, 0, box, 0.12));
  } else {
    TRY_GOTO(datamunge_plot_box(p, x, wl, q1, q2, q3, wh, NULL, 0, box, 0.5));
  }
  for (i = 0; i < ns; ++i) {
    double u;
    TRY_GOTO(datamunge_random_uniform(src, -1, 1, &u));
    jx[i] = rain ? x - 0.22 + 0.08 * u : x + 0.12 * u;
  }
  TRY_GOTO(datamunge_plot_points(p, jx, ns, s, ns, empty, dot, 2.5));
  st = DATAMUNGE_OK;
done:
  datamunge_free(s);
  datamunge_free(jx);
  return st;
}

datamunge_status datamunge_stats_plot_group_comparison(datamunge_plot_PlotBuilder* p, const double* const* groups,
                                                      const size_t* sizes, size_t k, const datamunge_text* names,
                                                      size_t n_names, datamunge_stats_PairwiseTest test,
                                                      datamunge_stats_PAdjustMethod adjust,
                                                      datamunge_stats_GroupPlotStyle style, double alpha,
                                                      int significant_only, uint64_t seed) {
  datamunge_stats_GroupPairTest* tests = NULL;
  size_t n_tests = 0, n_order = 0, *order = NULL, *tmp = NULL, *level = NULL, g, i, j;
  double *ticks = NULL, lo = 1e300, hi = -1e300, range, step, base, tick, top;
  datamunge_text* labels = NULL;
  char* numbers = NULL;
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_Source src;
  datamunge_text_buffer t = {0};
  const int rain = style == DATAMUNGE_STATS_GROUP_PLOT_RAINCLOUD;
  datamunge_status st;
  if (n_names != 0 && n_names != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_group_comparison: one name per group");
  if (!(alpha > 0 && alpha < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_group_comparison: alpha must lie in (0, 1)");
  DATAMUNGE_TRY(datamunge_stats_pairwise_group_tests(groups, sizes, k, test, adjust, &tests, &n_tests));
  for (g = 0; g < k; ++g)
    for (i = 0; i < sizes[g]; ++i) {
      const double v = groups[g][i];
      lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
  range = hi > lo ? hi - lo : 1.0;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  src = datamunge_random_MersenneTwister64_source(&mt);
  for (g = 0; g < k; ++g) {
    if (sizes[g] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_group_comparison: empty group");
      goto done;
    }
    TRY_GOTO(draw_group(p, groups[g], sizes[g], (double)(g + 1), rain, &src, &lo, &hi));
  }
  /* Brackets: shorter spans first, each on the lowest free level. */
  order = (size_t*)datamunge_alloc(3 * (n_tests ? n_tests : 1) * sizeof(size_t));
  ticks = (double*)datamunge_alloc(k * sizeof(double));
  labels = (datamunge_text*)datamunge_alloc(k * sizeof(datamunge_text));
  numbers = (char*)datamunge_alloc(k * 24);
  if (!order || !ticks || !labels || !numbers) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_comparison: out of memory");
    goto done;
  }
  tmp = order + n_tests, level = order + 2 * n_tests;
  for (i = 0; i < n_tests; ++i)
    if (!significant_only || tests[i].p_adjusted < alpha) order[n_order++] = i;
  sort_by_span(order, tmp, n_order, tests);
  step = 0.11 * range, base = hi + 0.06 * range, tick = 0.025 * range, top = hi;
  for (i = 0; i < n_order; ++i) {
    const datamunge_stats_GroupPairTest* r = &tests[order[i]];
    const double a = (double)(r->first + 1), b = (double)(r->second + 1);
    double y;
    datamunge_plot_RGB c;
    size_t lvl = 0;
    for (;; ++lvl) {
      int clash = 0;
      for (j = 0; j < i; ++j)
        if (level[j] == lvl) {
          const double u = (double)(tests[order[j]].first + 1), v = (double)(tests[order[j]].second + 1);
          clash |= !(b + 0.05 < u || a - 0.05 > v);
        }
      if (!clash) break;
    }
    level[i] = lvl;
    y = base + step * (double)lvl;
    c = r->p_adjusted < alpha ? kInk : kGrey;
    {
      const double x0[3] = {a + 0.04, a + 0.04, b - 0.04}, y0[3] = {y, y - tick, y - tick};
      const double x1[3] = {b - 0.04, a + 0.04, b - 0.04}, y1[3] = {y, y, y};
      TRY_GOTO(datamunge_plot_segments(p, x0, 3, y0, 3, x1, 3, y1, 3, c, 1.3));
    }
    if (r->p_adjusted < 0.001)
      datamunge_text_append(&t, datamunge_text_of("p < 0.001"));
    else
      datamunge_text_appendf(&t, "p = %.3f", r->p_adjusted);
    if (t.failed) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_comparison: out of memory");
      goto done;
    }
    TRY_GOTO(datamunge_plot_text(p, (a + b) / 2, y + 0.04 * range, datamunge_text_n(t.data, t.size), c, 11, 0.5));
    datamunge_text_buffer_free(&t);
    top = top < y + 0.07 * range ? y + 0.07 * range : top;
  }
  for (g = 0; g < k; ++g) {
    ticks[g] = (double)(g + 1);
    if (n_names) {
      labels[g] = names[g];
    } else {
      const int len = datamunge_text_snprintf(numbers + 24 * g, 24, "%zu", g + 1);
      labels[g] = datamunge_text_n(numbers + 24 * g, (size_t)len);
    }
  }
  TRY_GOTO(datamunge_plot_x_ticks(p, ticks, k, labels, k));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Group comparison")));
  datamunge_text_appendf(&t, "%s, %s-adjusted p-values",
                         test == DATAMUNGE_STATS_PAIRWISE_WELCH ? "Welch t-tests" : "Wilcoxon rank-sum tests",
                         adjust_name(adjust));
  if (t.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_group_comparison: out of memory");
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(t.data, t.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Group")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Value")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0.4, (double)k + 0.6));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * range, top + 0.03 * range));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(tests);
  datamunge_free(order);
  datamunge_free(ticks);
  datamunge_free(labels);
  datamunge_free(numbers);
  return st;
}
