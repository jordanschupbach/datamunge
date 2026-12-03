/** @file consensus_plots.c
 *  @brief Consensus matrix ordering, CDF, delta area and PAC.
 */
#include <datamunge/stats/consensus_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Out-of-memory error. */
static datamunge_status cs_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Element (i, j) of a matrix view. */
static double cs_at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

datamunge_status datamunge_stats_consensus_order(datamunge_cmat_f64 M, size_t* order) {
  static const char who[] = "consensus_order";
  const size_t n = M.rows;
  double* d = NULL;
  size_t *head = NULL, *tail, *next, *count;
  unsigned char* alive = NULL;
  size_t i, j, k, step, m;
  if (n == 0 || M.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus_order: consensus must be nonempty and square");
  if (n > SIZE_MAX / sizeof(double) / n) return cs_oom(who);
  /* Average linkage on 1 - M, tracking each cluster's leaf list (left then right) as a linked list. */
  d = (double*)datamunge_alloc(n * n * sizeof(double));
  head = (size_t*)datamunge_alloc(4 * n * sizeof(size_t));
  alive = (unsigned char*)datamunge_alloc(n);
  if (!d || !head || !alive) {
    datamunge_free(alive);
    datamunge_free(head);
    datamunge_free(d);
    return cs_oom(who);
  }
  tail = head + n, next = tail + n, count = next + n;
  for (i = 0; i < n; ++i) head[i] = tail[i] = i, next[i] = n, count[i] = 1, alive[i] = 1;
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) {
      const double v = cs_at(M, i, j);
      d[i * n + j] = i == j ? 0.0 : 1.0 - (isnan(v) ? 0.0 : v);
    }
  for (step = 1; step < n; ++step) {
    size_t a = n, b = n;
    double best = INFINITY, na, nb;
    for (i = 0; i < n; ++i)
      if (alive[i])
        for (j = i + 1; j < n; ++j)
          if (alive[j] && d[i * n + j] < best) best = d[i * n + j], a = i, b = j;
    if (a == n) {
      /* Every remaining distance is NaN or +inf (infinite consensus values); the C++ code indexed
       * past its arrays here. Merge the first two clusters instead. */
      for (i = 0; i < n && !alive[i]; ++i) {
      }
      for (j = i + 1; j < n && !alive[j]; ++j) {
      }
      a = i, b = j;
    }
    na = (double)count[a], nb = (double)count[b];
    for (k = 0; k < n; ++k)
      if (alive[k] && k != a && k != b) d[a * n + k] = d[k * n + a] = (na * d[a * n + k] + nb * d[b * n + k]) / (na + nb);
    next[tail[a]] = head[b], tail[a] = tail[b], count[a] += count[b];
    alive[b] = 0;
  }
  for (i = 0; i < n && !alive[i]; ++i) {
  }
  for (k = head[i], m = 0; k != n; k = next[k]) order[m++] = k;
  datamunge_free(alive);
  datamunge_free(head);
  datamunge_free(d);
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of @p v[0, n) with `<` (tmp has room for n). */
static void cs_sort(double* v, size_t n, double* tmp) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[o++] = v[a++];
      while (b < end) tmp[o++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

datamunge_status datamunge_stats_consensus_cdf(datamunge_cmat_f64 M, double** x_out, double** y_out, size_t* n_out) {
  static const char who[] = "consensus_cdf";
  double *v = NULL, *tmp = NULL, *x = NULL, *y = NULL;
  size_t i, j, m = 0, cap, k = 0;
  *x_out = NULL, *y_out = NULL, *n_out = 0;
  if (M.rows != M.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus_cdf: consensus must be square");
  for (i = 0; i < M.rows; ++i)
    for (j = i + 1; j < M.cols; ++j)
      if (isfinite(cs_at(M, i, j))) ++m;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus_cdf: no finite off-diagonal value");
  if (m > SIZE_MAX / sizeof(double) / 2) return cs_oom(who);
  cap = m;
  v = (double*)datamunge_alloc(2 * m * sizeof(double));
  x = (double*)datamunge_alloc(cap * sizeof(double));
  y = (double*)datamunge_alloc(cap * sizeof(double));
  if (!v || !x || !y) {
    datamunge_free(y);
    datamunge_free(x);
    datamunge_free(v);
    return cs_oom(who);
  }
  tmp = v + m, m = 0;
  for (i = 0; i < M.rows; ++i)
    for (j = i + 1; j < M.cols; ++j)
      if (isfinite(cs_at(M, i, j))) v[m++] = cs_at(M, i, j);
  cs_sort(v, m, tmp);
  for (i = 0; i < m; ++i)
    if (i + 1 == m || v[i + 1] != v[i]) x[k] = v[i], y[k] = (double)(i + 1) / (double)m, ++k;
  datamunge_free(v);
  *x_out = x, *y_out = y, *n_out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_consensus_cdf_area(datamunge_cmat_f64 M, double* out) {
  double *x = NULL, *y = NULL, a = 0;
  size_t n = 0, i;
  DATAMUNGE_TRY(datamunge_stats_consensus_cdf(M, &x, &y, &n));
  for (i = 1; i < n; ++i) a += (x[i] - x[i - 1]) * y[i - 1]; /* exact area under the right-continuous step */
  datamunge_free(y);
  datamunge_free(x);
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_consensus_delta_area(const double* A, size_t n, double* d) {
  double best;
  size_t k;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus_delta_area: no areas");
  d[0] = A[0];
  best = A[0];
  for (k = 1; k < n; ++k) {
    d[k] = best > 0 ? (A[k] - best) / best : 0.0;
    best = best < A[k] ? A[k] : best;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_proportion_ambiguous(datamunge_cmat_f64 M, double lo, double hi, double* out) {
  size_t total = 0, mid = 0, i, j;
  if (!(lo < hi)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_ambiguous: lower must be below upper");
  if (M.rows != M.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_ambiguous: consensus must be square");
  for (i = 0; i < M.rows; ++i)
    for (j = i + 1; j < M.cols; ++j) {
      const double v = cs_at(M, i, j);
      if (isfinite(v)) ++total, mid += (v > lo && v < hi);
    }
  if (total == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_ambiguous: no finite off-diagonal value");
  *out = (double)mid / (double)total;
  return DATAMUNGE_OK;
}

/** @brief Sets one text of @p p from @p b and empties @p b. */
static datamunge_status cs_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b, const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return cs_oom(who);
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

datamunge_status datamunge_stats_plot_consensus_matrix(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 M,
                                                       datamunge_text title, const datamunge_text* names,
                                                       size_t n_names) {
  static const char who[] = "plot_consensus_matrix";
  static const datamunge_plot_RGB palette[3] = {{255, 255, 255, 1.0}, {37, 99, 235, 1.0}, {23, 37, 84, 1.0}};
  const size_t n = M.rows;
  size_t *order = NULL, a, b;
  double *z = NULL, pac;
  datamunge_cvec_f64* rows = NULL;
  datamunge_text* labels = NULL;
  datamunge_plot_HeatmapOptions ho = datamunge_plot_HeatmapOptions_default();
  datamunge_text_buffer t = {0};
  datamunge_status st = DATAMUNGE_OK;
  order = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!order) return cs_oom(who);
  if ((st = datamunge_stats_consensus_order(M, order)) != DATAMUNGE_OK) goto done;
  if (n_names && n_names != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_consensus_matrix: one name per observation");
    goto done;
  }
  z = (double*)datamunge_alloc(n * n * sizeof(double));
  rows = (datamunge_cvec_f64*)datamunge_alloc(n * sizeof(*rows));
  labels = (datamunge_text*)datamunge_alloc(n * sizeof(*labels));
  if (!z || !rows || !labels) {
    st = cs_oom(who);
    goto done;
  }
  for (a = 0; a < n; ++a) {
    for (b = 0; b < n; ++b) {
      const double v = cs_at(M, order[a], order[b]);
      z[a * n + b] = a == b ? 1.0 : (isnan(v) ? 0.0 : v);
    }
    rows[a] = datamunge_cvec_f64_of(z + a * n, n);
  }
  ho.has_scale = true;
  if ((st = datamunge_plot_ColorScale_sequential(0.0, 1.0, palette, 3, &ho.scale)) != DATAMUNGE_OK) goto done;
  ho.color_bar_label = datamunge_text_of("consensus");
  ho.cell_border.r = 255, ho.cell_border.g = 255, ho.cell_border.b = 255, ho.cell_border.alpha = n > 40 ? 0.0 : 1.0;
  if (n_names && n <= 40) {
    for (a = 0; a < n; ++a) labels[a] = names[order[a]];
    ho.row_labels = labels, ho.n_row_labels = n, ho.col_labels = labels, ho.n_col_labels = n;
  }
  if ((st = datamunge_plot_heatmap(p, rows, n, &ho)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_stats_proportion_ambiguous(M, 0.1, 0.9, &pac)) != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(&t, "%zu observations; %.1f%% of pairs ambiguous (0.1\xe2\x80\x93" "0.9)", n, 100 * pac);
  if ((st = cs_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if (n_names == 0 || n > 40) {
    if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("observations, ordered"))) !=
        DATAMUNGE_OK)
      goto done;
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("observations, ordered"));
  }
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(labels);
  datamunge_free(rows);
  datamunge_free(z);
  datamunge_free(order);
  return st;
}

/** @brief "<who>: one consensus matrix per cluster count" unless the counts match and are > 0. */
static datamunge_status cs_check_sets(size_t nk, size_t nm, const char* who) {
  if (nk == 0 || nk != nm)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one consensus matrix per cluster count", who);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_consensus_cdf(datamunge_plot_PlotBuilder* p, const size_t* ks, size_t nk,
                                                    const datamunge_cmat_f64* ms, size_t nm) {
  static const char who[] = "plot_consensus_cdf";
  const datamunge_plot_RGB* pal = NULL;
  const size_t npal = datamunge_plot_class_palette(&pal);
  size_t best = 0, q;
  double best_pac = INFINITY;
  datamunge_text_buffer t = {0};
  char fv[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(cs_check_sets(nk, nm, who));
  for (q = 0; q < nk; ++q) {
    double *x = NULL, *y = NULL, *sx = NULL, *sy, prev = 0, pac;
    size_t n = 0, i, m = 0;
    if ((st = datamunge_stats_consensus_cdf(ms[q], &x, &y, &n)) != DATAMUNGE_OK) goto done;
    sx = (double*)datamunge_alloc((4 * n + 4) * sizeof(double));
    if (!sx) {
      datamunge_free(y);
      datamunge_free(x);
      st = cs_oom(who);
      goto done;
    }
    sy = sx + 2 * n + 2;
    sx[m] = 0.0, sy[m] = 0.0, ++m; /* step function */
    for (i = 0; i < n; ++i) {
      sx[m] = x[i], sy[m] = prev, ++m;
      sx[m] = x[i], sy[m] = y[i], ++m;
      prev = y[i];
    }
    sx[m] = 1.0, sy[m] = 1.0, ++m;
    datamunge_free(y);
    datamunge_free(x);
    if ((st = datamunge_stats_proportion_ambiguous(ms[q], 0.1, 0.9, &pac)) != DATAMUNGE_OK) {
      datamunge_free(sx);
      goto done;
    }
    if (pac < best_pac) best_pac = pac, best = q;
    datamunge_plot_format_value(pac, 3, fv, sizeof fv);
    datamunge_text_appendf(&t, "K = %zu (PAC %s)", ks[q], fv);
    if (t.failed) st = cs_oom(who);
    else st = datamunge_plot_line(p, sx, m, sy, m, datamunge_text_n(t.data, t.size), pal[q % npal], 2.0);
    datamunge_text_buffer_free(&t);
    datamunge_free(sx);
    if (st != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, 1)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.02)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Consensus CDF"))) != DATAMUNGE_OK)
    goto done;
  datamunge_plot_format_value(best_pac, 3, fv, sizeof fv);
  datamunge_text_appendf(&t, "lowest PAC at K = %zu (%s)", ks[best], fv);
  if ((st = cs_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("consensus value"))) != DATAMUNGE_OK)
    goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("share of pairs at or below"));
done:
  datamunge_text_buffer_free(&t);
  return st;
}

datamunge_status datamunge_stats_plot_consensus_delta_area(datamunge_plot_PlotBuilder* p, const size_t* ks, size_t nk,
                                                           const datamunge_cmat_f64* ms, size_t nm) {
  static const char who[] = "plot_consensus_delta_area";
  static const datamunge_plot_RGB blue = {37, 99, 235, 1.0}, slate = {148, 163, 184, 1.0},
                                  orange = {234, 88, 12, 1.0};
  double *areas = NULL, *x, *d;
  datamunge_text* ticks = NULL;
  datamunge_text_buffer names = {0}, t = {0};
  size_t q, stop, off;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(cs_check_sets(nk, nm, who));
  if (nk > SIZE_MAX / sizeof(double) / 3) return cs_oom(who);
  areas = (double*)datamunge_alloc(3 * nk * sizeof(double));
  ticks = (datamunge_text*)datamunge_alloc(nk * sizeof(*ticks));
  if (!areas || !ticks) {
    st = cs_oom(who);
    goto done;
  }
  x = areas + nk, d = x + nk;
  for (q = 0; q < nk; ++q) {
    if ((st = datamunge_stats_consensus_cdf_area(ms[q], &areas[q])) != DATAMUNGE_OK) goto done;
    x[q] = (double)ks[q];
  }
  if ((st = datamunge_stats_consensus_delta_area(areas, nk, d)) != DATAMUNGE_OK) goto done;
  stop = nk - 1;
  for (q = 1; q < nk; ++q)
    if (d[q] < 0.1) {
      stop = q - 1;
      break;
    }
  for (q = 0; q < nk; ++q) {
    datamunge_text_appendf(&names, "%zu", ks[q]);
    datamunge_text_append(&names, datamunge_text_n("", 1));
  }
  if (names.failed) {
    st = cs_oom(who);
    goto done;
  }
  for (q = 0, off = 0; q < nk; ++q) ticks[q] = datamunge_text_of(names.data + off), off += ticks[q].size + 1;
  if ((st = datamunge_plot_line(p, x, nk, d, nk, datamunge_text_of(""), blue, 2.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(p, x, nk, d, nk, datamunge_text_of("\xce\x94(K)"), blue, 6.0)) != DATAMUNGE_OK)
    goto done;
  {
    const double lx[2] = {x[0], x[nk - 1]}, ly[2] = {0.1, 0.1};
    if ((st = datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of("\xce\x94 = 0.1"), slate, 1.2)) != DATAMUNGE_OK)
      goto done;
  }
  datamunge_text_appendf(&t, "K = %zu", ks[stop]);
  if (t.failed) {
    st = cs_oom(who);
    goto done;
  }
  if ((st = datamunge_plot_points(p, &x[stop], 1, &d[stop], 1, datamunge_text_n(t.data, t.size), orange, 10.0)) !=
      DATAMUNGE_OK)
    goto done;
  datamunge_text_buffer_free(&t);
  if ((st = datamunge_plot_x_ticks(p, x, nk, ticks, nk)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Relative change in CDF area"))) !=
      DATAMUNGE_OK)
    goto done;
  datamunge_text_appendf(&t, "\xce\x94 falls below 0.1 after K = %zu", ks[stop]);
  if ((st = cs_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("clusters K"))) != DATAMUNGE_OK)
    goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("\xce\x94(K)"));
done:
  datamunge_text_buffer_free(&t);
  datamunge_text_buffer_free(&names);
  datamunge_free(ticks);
  datamunge_free(areas);
  return st;
}
