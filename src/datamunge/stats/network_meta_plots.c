/** @file network_meta_plots.c
 *  @brief Treatment network, league table and cumulative ranking plots (C port of the C++
 *         network_meta_plots.cpp). */

#include <datamunge/stats/network_meta_plots.h>

#include <datamunge/base/alloc.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

static const double kPi = 3.141592653589793; /* std::numbers::pi */

static const datamunge_plot_RGB kPalette[8] = {{37, 99, 235, 1.0},  {220, 38, 38, 1.0},  {22, 163, 74, 1.0},
                                               {217, 119, 6, 1.0},  {124, 58, 237, 1.0}, {8, 145, 178, 1.0},
                                               {219, 39, 119, 1.0}, {75, 85, 99, 1.0}};

/* Validates the name count (as the C++ default_names()). */
static datamunge_status check_names(size_t n_names, size_t t, const char* who) {
  if (n_names != 0 && n_names != t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one name per treatment", who);
  return DATAMUNGE_OK;
}

/* Resets @p b and appends treatment i's name (given, or "T<i+1>"). */
static void put_name(datamunge_text_buffer* b, const datamunge_text* names, size_t n_names, size_t i) {
  b->size = 0;
  if (b->data) b->data[0] = '\0';
  if (n_names) datamunge_text_append(b, names[i]);
  else datamunge_text_appendf(b, "T%zu", i + 1);
}

/* Stable insertion sort of order[] by decreasing key (comp(a, b) = key[a] > key[b]). */
static void sort_desc(size_t* order, size_t n, const double* key) {
  size_t i, j;
  for (i = 1; i < n; ++i) {
    const size_t x = order[i];
    for (j = i; j > 0 && key[x] > key[order[j - 1]]; --j) order[j] = order[j - 1];
    order[j] = x;
  }
}

typedef struct edge {
  size_t i, j;
} edge;

static int by_edge(const void* a, const void* b) {
  const edge *x = (const edge*)a, *y = (const edge*)b;
  if (x->i != y->i) return x->i < y->i ? -1 : 1;
  return x->j < y->j ? -1 : x->j > y->j ? 1 : 0;
}

datamunge_status datamunge_stats_plot_network(datamunge_plot_PlotBuilder* p, const datamunge_stats_NetworkStudy* studies,
                                             size_t n_studies, const datamunge_text* names, size_t n_names) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, ink = DATAMUNGE_STATS_PLOT_INK,
                                  edge_color = {100, 116, 139, 0.7};
  size_t t = n_names, s, a, b, i, n_pairs = 0, n_edges = 0, e;
  edge* pairs = NULL;
  int *counts = NULL, *per = NULL, emax = 1, nmax = 1;
  double *x = NULL, *y = NULL;
  datamunge_text_buffer label = {0};
  datamunge_status st;
  char buf[64], sub[160];
  if (n_studies == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network: no studies");
  for (s = 0; s < n_studies; ++s)
    for (a = 0; a < studies[s].treatments_size; ++a) {
      const size_t k = studies[s].treatments[a];
      if (n_names && k >= n_names)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network: treatment index without a name");
      if (k == SIZE_MAX) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_network: out of memory");
      t = t < k + 1 ? k + 1 : t;
    }
  DATAMUNGE_TRY(check_names(n_names, t, "plot_network"));
  for (s = 0; s < n_studies; ++s) {
    const size_t m = studies[s].treatments_size;
    n_pairs += m ? m * (m - 1) / 2 : 0;
  }
  pairs = (edge*)datamunge_alloc((n_pairs ? n_pairs : 1) * sizeof *pairs);
  counts = (int*)datamunge_alloc((n_pairs ? n_pairs : 1) * sizeof *counts);
  per = (int*)datamunge_calloc(t ? t : 1, sizeof *per);
  x = (double*)datamunge_alloc((t ? 2 * t : 1) * sizeof *x);
  if (!pairs || !counts || !per || !x) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_network: out of memory");
    goto done;
  }
  y = x + t;
  n_pairs = 0;
  for (s = 0; s < n_studies; ++s) {
    const size_t* tr = studies[s].treatments;
    const size_t m = studies[s].treatments_size;
    for (a = 0; a < m; ++a) ++per[tr[a]];
    for (a = 0; a < m; ++a)
      for (b = a + 1; b < m; ++b) {
        pairs[n_pairs].i = tr[b] < tr[a] ? tr[b] : tr[a];
        pairs[n_pairs].j = tr[a] < tr[b] ? tr[b] : tr[a];
        ++n_pairs;
      }
  }
  /* std::map order: lexicographic (i, j); equal keys are merged into a count. */
  qsort(pairs, n_pairs, sizeof *pairs, by_edge);
  for (e = 0; e < n_pairs; ++e) {
    if (n_edges && pairs[n_edges - 1].i == pairs[e].i && pairs[n_edges - 1].j == pairs[e].j) {
      ++counts[n_edges - 1];
    } else {
      pairs[n_edges] = pairs[e], counts[n_edges] = 1;
      ++n_edges;
    }
  }
  for (i = 0; i < t; ++i) {
    const double ang = kPi / 2 + 2 * kPi * (double)i / (double)t;
    x[i] = cos(ang), y[i] = sin(ang);
  }
  for (e = 0; e < n_edges; ++e) emax = emax < counts[e] ? counts[e] : emax;
  for (i = 0; i < t; ++i) nmax = nmax < per[i] ? per[i] : nmax;
  for (e = 0; e < n_edges; ++e) {
    const size_t pi = pairs[e].i, pj = pairs[e].j;
    CHECK(datamunge_plot_segments(p, &x[pi], 1, &y[pi], 1, &x[pj], 1, &y[pj], 1, edge_color,
                                  1.5 + 10.0 * counts[e] / emax));
  }
  for (e = 0; e < n_edges; ++e) {
    const size_t pi = pairs[e].i, pj = pairs[e].j;
    /* Count label beside the edge, offset perpendicular to the edge so that crossing edges
       keep their labels apart; 42% along the edge so that diameters do not share a spot. */
    const double dx = x[pj] - x[pi], dy = y[pj] - y[pi], len = hypot(dx, dy);
    const double mx = x[pi] + 0.42 * dx - 0.13 * dy / len, my = y[pi] + 0.42 * dy + 0.13 * dx / len - 0.03;
    datamunge_text_snprintf(buf, sizeof buf, "%d", counts[e]);
    CHECK(datamunge_plot_text(p, mx, my, datamunge_text_of(buf), ink, 12, 0.5));
  }
  for (i = 0; i < t; ++i) {
    CHECK(datamunge_plot_points(p, &x[i], 1, &y[i], 1, datamunge_text_n(NULL, 0), blue,
                                8 + 14 * sqrt((double)per[i] / nmax)));
    /* Name outside the node: beyond it radially, further for nodes at the sides. */
    put_name(&label, names, n_names, i);
    datamunge_text_appendf(&label, " (%d)", per[i]);
    if (label.failed) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_network: out of memory");
      goto done;
    }
    CHECK(datamunge_plot_text(p, x[i] * (1 + 0.55 * fabs(x[i])), y[i] * 1.27 - 0.03,
                              datamunge_text_n(label.data, label.size), ink, 12, 0.5));
  }
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Treatment network")));
  datamunge_text_snprintf(sub, sizeof sub, "%zu treatments, %zu studies, %zu direct comparisons", t, n_studies,
                          n_edges);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_n(NULL, 0)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_n(NULL, 0)));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -2.0, 2.0));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -1.45, 1.45));
  datamunge_plot_settings(p)->hide_axes = true;
  datamunge_plot_settings(p)->show_grid = false;
  st = DATAMUNGE_OK;
done:
  datamunge_free(pairs);
  datamunge_free(counts);
  datamunge_free(per);
  datamunge_free(x);
  datamunge_text_buffer_free(&label);
  return st;
}

static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

static bool covers(datamunge_cmat_f64 m, size_t t) { return m.rows >= t && m.cols >= t; }

datamunge_status datamunge_stats_plot_league(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 estimate,
                                            datamunge_cmat_f64 lower, datamunge_cmat_f64 upper,
                                            const double* p_scores, size_t n_p_scores, const datamunge_text* names,
                                            size_t n_names, bool ratio_scale, bool larger_is_better) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED,
                                  ink = DATAMUNGE_STATS_PLOT_INK, diag = {241, 245, 249, 1.0},
                                  white = {255, 255, 255, 1.0};
  const size_t t = estimate.rows;
  size_t *order, r, c, i, j;
  double emax = 1e-12, n;
  datamunge_text_buffer name = {0};
  datamunge_status st;
  char buf[720]; /* "[%.2f, %.2f]" of two values near DBL_MAX */
  DATAMUNGE_TRY(check_names(n_names, t, "plot_league"));
  if (!covers(estimate, t) || !covers(lower, t) || !covers(upper, t))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_league: estimate, lower and upper must be at least t x t");
  order = (size_t*)datamunge_alloc((t ? t : 1) * sizeof *order);
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_league: out of memory");
  for (i = 0; i < t; ++i) order[i] = i;
  if (n_p_scores == t) sort_desc(order, t, p_scores);
  for (i = 0; i < t; ++i)
    for (j = 0; j < t; ++j) {
      const double a = fabs(at(estimate, i, j));
      emax = emax < a ? a : emax;
    }
  n = (double)t;
  for (r = 0; r < t; ++r)
    for (c = 0; c < t; ++c) {
      const double x0 = (double)c, y0 = n - 1 - (double)r;
      const double px[4] = {x0, x0 + 1, x0 + 1, x0}, py[4] = {y0, y0, y0 + 1, y0 + 1};
      double e, s, ratio, lo, hi;
      bool sig, favours_row;
      datamunge_plot_RGB base, fill, text_ink;
      i = order[r], j = order[c];
      if (i == j) {
        CHECK(datamunge_plot_polygon(p, px, 4, py, 4, diag, true));
        put_name(&name, names, n_names, i);
        if (name.failed) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_league: out of memory");
          goto done;
        }
        CHECK(datamunge_plot_text(p, x0 + 0.5, y0 + 0.45, datamunge_text_n(name.data, name.size), ink, 12, 0.5));
        continue;
      }
      e = at(estimate, i, j), lo = at(lower, i, j), hi = at(upper, i, j);
      sig = lo > 0 || hi < 0;
      favours_row = larger_is_better ? e > 0 : e < 0;
      ratio = fabs(e) / emax;
      s = (ratio < 1.0 ? ratio : 1.0) * (sig ? 0.85 : 0.35);
      base = favours_row ? blue : red;
      fill.r = (uint8_t)(255 + s * (base.r - 255.0));
      fill.g = (uint8_t)(255 + s * (base.g - 255.0));
      fill.b = (uint8_t)(255 + s * (base.b - 255.0));
      fill.alpha = 1.0;
      CHECK(datamunge_plot_polygon(p, px, 4, py, 4, fill, true));
      text_ink = s > 0.55 ? white : ink;
      datamunge_text_snprintf(buf, sizeof buf, "%.2f", ratio_scale ? exp(e) : e);
      CHECK(datamunge_plot_text(p, x0 + 0.5, y0 + 0.58, datamunge_text_of(buf), text_ink, 13, 0.5));
      datamunge_text_snprintf(buf, sizeof buf, "[%.2f, %.2f]", ratio_scale ? exp(lo) : lo, ratio_scale ? exp(hi) : hi);
      CHECK(datamunge_plot_text(p, x0 + 0.5, y0 + 0.3, datamunge_text_of(buf), text_ink, 10, 0.5));
    }
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("League table")));
  datamunge_text_snprintf(buf, sizeof buf, "row vs column%s; blue favours row, red column; pale: CI includes %s",
                          ratio_scale ? " ratio" : "", ratio_scale ? "1" : "0");
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(buf)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_n(NULL, 0)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_n(NULL, 0)));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, n));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, n));
  datamunge_plot_settings(p)->hide_axes = true;
  datamunge_plot_settings(p)->show_grid = false;
  st = DATAMUNGE_OK;
done:
  datamunge_free(order);
  datamunge_text_buffer_free(&name);
  return st;
}

datamunge_status datamunge_stats_plot_network_ranking(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 cumulative,
                                                     const double* sucra, size_t n_sucra, size_t draws,
                                                     const datamunge_text* names, size_t n_names) {
  const size_t t = cumulative.rows;
  size_t *order = NULL, k, r;
  double *rx = NULL, *cy;
  char (*lab)[24] = NULL;
  datamunge_text* labels = NULL;
  datamunge_text_buffer name = {0};
  datamunge_status st;
  char sub[160];
  DATAMUNGE_TRY(check_names(n_names, t, "plot_network_ranking"));
  if (cumulative.cols < t || n_sucra < t)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_network_ranking: cumulative must have t columns and sucra t values");
  order = (size_t*)datamunge_alloc((t ? t : 1) * sizeof *order);
  rx = (double*)datamunge_alloc((t ? 2 * t : 1) * sizeof *rx);
  lab = (char(*)[24])datamunge_alloc((t ? t : 1) * sizeof *lab);
  labels = (datamunge_text*)datamunge_alloc((t ? t : 1) * sizeof *labels);
  if (!order || !rx || !lab || !labels) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_network_ranking: out of memory");
    goto done;
  }
  cy = rx + t;
  for (k = 0; k < t; ++k) order[k] = k;
  sort_desc(order, t, sucra);
  for (r = 0; r < t; ++r) rx[r] = (double)(r + 1);
  for (k = 0; k < t; ++k) {
    const size_t i = order[k];
    const datamunge_plot_RGB c = kPalette[k % 8];
    for (r = 0; r < t; ++r) cy[r] = at(cumulative, i, r);
    put_name(&name, names, n_names, i);
    datamunge_text_appendf(&name, " (SUCRA %.2f)", sucra[i]);
    if (name.failed) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_network_ranking: out of memory");
      goto done;
    }
    CHECK(datamunge_plot_line(p, rx, t, cy, t, datamunge_text_n(name.data, name.size), c, 2.2));
    CHECK(datamunge_plot_points(p, rx, t, cy, t, datamunge_text_n(NULL, 0), c, 4.5));
  }
  for (r = 0; r < t; ++r) {
    datamunge_text_snprintf(lab[r], sizeof lab[r], "%zu", r + 1);
    labels[r] = datamunge_text_of(lab[r]);
  }
  CHECK(datamunge_plot_x_ticks(p, rx, t, labels, t));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Cumulative ranking")));
  datamunge_text_snprintf(sub, sizeof sub, "probability of being among the best r; %zu draws", draws);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Rank r")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Cumulative probability")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0.8, (double)t + 0.2));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.45));
  st = DATAMUNGE_OK;
done:
  datamunge_free(order);
  datamunge_free(rx);
  datamunge_free(lab);
  datamunge_free(labels);
  datamunge_text_buffer_free(&name);
  return st;
}
