/** @file bart_plots.c
 *  @brief Residual-SD, tree-size, variable-inclusion and partial-dependence panels for BART (C
 *         port of bart_plots.cpp).
 */
#include <datamunge/stats/bart_plots.h>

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
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

#define AT(m, i, j) (m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride]

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_bart: out of memory"); }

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

/** Linear-interpolation quantile of v (sorted in place; tmp has room for n). */
static double quantile_of(double* v, double* tmp, size_t n, double p) {
  double pos;
  size_t i;
  merge_sort(v, tmp, n);
  pos = p * (double)(n - 1);
  i = (size_t)pos;
  return i + 1 < n ? v[i] + (pos - (double)i) * (v[i + 1] - v[i]) : v[i];
}

/** Quantile of a copy of v (work has room for 2n). */
static double quantile_copy(const double* v, double* work, size_t n, double p) {
  memcpy(work, v, n * sizeof(double));
  return quantile_of(work, work + n, n, p);
}

static datamunge_status set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

datamunge_status datamunge_stats_plot_bart_check(size_t p, size_t n_names, size_t grid_points, const size_t* dependence,
                                                size_t n_dependence, size_t split_features) {
  size_t k;
  if (n_names != p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: one name per predictor");
  if (grid_points < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: need at least 2 grid points");
  for (k = 0; k < n_dependence; ++k)
    if (dependence[k] >= p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: predictor index out of range");
  if (split_features != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: x does not match the model's predictors");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_bart_noise_sd(datamunge_plot_PlotBuilder* pl, const double* sigma, size_t n) {
  static const datamunge_plot_RGB bar = {147, 197, 253, 1.0};
  enum { bins = 25 };
  double lo, hi, width, c[bins], mean = 0.0, cmax, *work = NULL;
  datamunge_text_buffer t = {0};
  size_t i, b;
  datamunge_status st;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: no draws");
  lo = sigma[0], hi = sigma[0];
  for (i = 1; i < n; ++i) {
    if (sigma[i] < lo) lo = sigma[i];
    if (!(sigma[i] < hi)) hi = sigma[i];
  }
  width = hi > lo ? (hi - lo) / (double)bins : 1.0;
  for (b = 0; b < bins; ++b) c[b] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t k = (size_t)((sigma[i] - lo) / width);
    c[bins - 1 < k ? bins - 1 : k] += 1.0 / ((double)n * width);
  }
  for (b = 0; b < bins; ++b) {
    const double a = lo + width * (double)b, e = a + width;
    if (c[b] > 0) {
      const double px[4] = {a, e, e, a}, py[4] = {0, 0, c[b], c[b]};
      DATAMUNGE_TRY(datamunge_plot_polygon(pl, px, 4, py, 4, bar, true));
    }
  }
  for (i = 0; i < n; ++i) mean = mean + sigma[i];
  mean = mean / (double)n;
  DATAMUNGE_TRY(datamunge_plot_abline_v(pl, mean, kInk, 1.5));
  work = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!work) return no_memory();
  datamunge_text_appendf(&t, "mean %.3g; 95%% interval [%.3g, ", mean, quantile_copy(sigma, work, n, 0.025));
  datamunge_text_appendf(&t, "%.3g]; %zu draws", quantile_copy(sigma, work, n, 0.975), n);
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Residual SD")));
  TRY_GOTO(set_buffer(pl, DATAMUNGE_PLOT_SUBTITLE, &t));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("\xcf\x83")));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Posterior density")));
  cmax = c[0];
  for (b = 1; b < bins; ++b)
    if (cmax < c[b]) cmax = c[b];
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(pl), 0, cmax * 1.15));
  st = DATAMUNGE_OK;
done:
  datamunge_free(work);
  datamunge_text_buffer_free(&t);
  return st;
}

/** Stable merge sort of sizes. */
static void sort_sizes(size_t* a, size_t* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) tmp[k++] = a[r] < a[l] ? a[r++] : a[l++];
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_plot_bart_tree_sizes(datamunge_plot_PlotBuilder* pl, const size_t* leaves, size_t n) {
  size_t *s = NULL, i, m = 0;
  double *buf = NULL, total = 0, sum = 0, top = 0;
  datamunge_text_buffer t = {0};
  datamunge_status st;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: no trees");
  s = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  buf = (double*)datamunge_alloc(4 * n * sizeof(double));
  if (!s || !buf) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < n; ++i) total += 1, sum += (double)leaves[i];
  memcpy(s, leaves, n * sizeof(size_t));
  sort_sizes(s, s + n, n);
  {
    double *x0 = buf, *y0 = buf + n, *x1 = buf + 2 * n, *y1 = buf + 3 * n;
    for (i = 0; i < n;) {
      size_t j = i;
      double c = 0;
      while (j < n && s[j] == s[i]) c += 1, ++j;
      c /= total;
      x0[m] = (double)s[i], x1[m] = (double)s[i], y0[m] = 0, y1[m] = c;
      top = top < c ? c : top;
      ++m;
      i = j;
    }
    TRY_GOTO(datamunge_plot_segments(pl, x0, m, y0, m, x1, m, y1, m, kBlue, 14.0));
  }
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Tree size")));
  datamunge_text_appendf(&t, "mean %.2f leaves per tree", sum / total);
  TRY_GOTO(set_buffer(pl, DATAMUNGE_PLOT_SUBTITLE, &t));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Leaves")));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Share of trees")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(pl), 0.3, (double)s[n - 1] + 0.7));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(pl), 0, top * 1.15));
  st = DATAMUNGE_OK;
done:
  datamunge_free(s);
  datamunge_free(buf);
  datamunge_text_buffer_free(&t);
  return st;
}

datamunge_status datamunge_stats_plot_bart_inclusion(datamunge_plot_PlotBuilder* pl, datamunge_cmat_f64 splits,
                                                    const datamunge_text* names, size_t n_names) {
  const size_t p = splits.cols, D = splits.rows;
  const datamunge_text empty = {"", 0};
  double *prop = NULL, *work = NULL, *y = NULL, *m, *lo, *hi;
  datamunge_text* labels = NULL;
  size_t d, j, np = 0;
  datamunge_status st;
  if (n_names != p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: one name per predictor");
  if (p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: no predictors");
  prop = (double*)datamunge_alloc((D * p + 1) * sizeof(double)); /* prop[j * D + k] */
  work = (double*)datamunge_alloc((2 * D + 1) * sizeof(double));
  y = (double*)datamunge_alloc(4 * p * sizeof(double));
  labels = (datamunge_text*)datamunge_alloc(p * sizeof(datamunge_text));
  if (!prop || !work || !y || !labels) {
    st = no_memory();
    goto done;
  }
  m = y + p, lo = y + 2 * p, hi = y + 3 * p;
  for (d = 0; d < D; ++d) {
    double t = 0;
    for (j = 0; j < p; ++j) t += AT(splits, d, j);
    if (t > 0) {
      for (j = 0; j < p; ++j) prop[j * D + np] = AT(splits, d, j) / t;
      ++np;
    }
  }
  for (j = 0; j < p; ++j) {
    const double r = (double)(p - 1 - j);
    labels[p - 1 - j] = names[j];
    y[j] = r;
    if (np == 0) {
      m[j] = 0, lo[j] = 0, hi[j] = 0;
      continue;
    }
    {
      double s = 0.0;
      size_t k;
      for (k = 0; k < np; ++k) s = s + prop[j * D + k];
      m[j] = s / (double)np;
    }
    lo[j] = quantile_copy(prop + j * D, work, np, 0.025), hi[j] = quantile_copy(prop + j * D, work, np, 0.975);
  }
  TRY_GOTO(datamunge_plot_abline_v(pl, 1.0 / (double)p, kRed, 1.0));
  TRY_GOTO(datamunge_plot_segments(pl, lo, p, y, p, hi, p, y, p, kBlue, 2.0));
  TRY_GOTO(datamunge_plot_points(pl, m, p, y, p, empty, kInk, 5));
  TRY_GOTO(datamunge_plot_y_tick_labels(pl, labels, p));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Variable inclusion")));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_SUBTITLE,
                                   datamunge_text_of("share of splits: mean, 95% interval; red: 1 / p")));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Inclusion proportion")));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_Y_LABEL, empty));
  {
    double hmax = hi[0], right;
    for (j = 1; j < p; ++j)
      if (hmax < hi[j]) hmax = hi[j];
    right = hmax * 1.15 + 0.02;
    TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(pl), 0, right < 1.0 ? right : 1.0));
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(pl), -0.6, (double)p - 0.4));
  st = DATAMUNGE_OK;
done:
  datamunge_free(prop);
  datamunge_free(work);
  datamunge_free(y);
  datamunge_free(labels);
  return st;
}

datamunge_status datamunge_stats_bart_dependence_grid(datamunge_cmat_f64 x, size_t j, size_t grid_points, double* grid,
                                                     size_t* g, int* banded) {
  const size_t n = x.rows;
  double* v = NULL;
  size_t i, distinct = 0;
  *g = 0, *banded = 0;
  if (n) {
    v = (double*)datamunge_alloc(2 * n * sizeof(double));
    if (!v) return no_memory();
    for (i = 0; i < n; ++i) v[i] = AT(x, i, j);
    merge_sort(v, v + n, n);
    /* std::set: keep the first of each run of equivalent values. */
    for (i = 0; i < n; ++i)
      if (distinct == 0 || v[distinct - 1] < v[i]) v[distinct++] = v[i];
  }
  if (distinct <= grid_points) {
    if (distinct) memcpy(grid, v, distinct * sizeof(double));
    *g = distinct;
  } else {
    datamunge_stats_detail_linspace(v[0], v[distinct - 1], grid_points, grid);
    *g = grid_points;
    *banded = 1;
  }
  datamunge_free(v);
  return DATAMUNGE_OK;
}

void datamunge_stats_bart_dependence_query(datamunge_cmat_f64 x, size_t j, const double* grid, size_t g, double* out) {
  const size_t n = x.rows, p = x.cols;
  size_t k, i, c;
  for (k = 0; k < g; ++k)
    for (i = 0; i < n; ++i)
      for (c = 0; c < p; ++c) out[(k * n + i) * p + c] = c == j ? grid[k] : AT(x, i, c);
}

datamunge_status datamunge_stats_plot_bart_dependence(datamunge_plot_PlotBuilder* pl, const double* grid, size_t g,
                                                     int banded, datamunge_cmat_f64 draws, size_t n,
                                                     datamunge_text name) {
  static const datamunge_plot_RGB band = {147, 197, 253, 0.45};
  const size_t D = draws.rows;
  const datamunge_text empty = {"", 0};
  double *buf = NULL, *mean, *lo, *hi, *pd, *work, *px, *py;
  datamunge_text_buffer t = {0};
  size_t k, d, i;
  double a, b, mmax, mmin;
  datamunge_status st;
  if (g == 0 || D == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bart: empty partial dependence");
  buf = (double*)datamunge_alloc((3 * g + 3 * D + 4 * g) * sizeof(double));
  if (!buf) return no_memory();
  mean = buf, lo = buf + g, hi = buf + 2 * g, pd = buf + 3 * g, work = pd + D, px = work + 2 * D, py = px + 2 * g;
  for (k = 0; k < g; ++k) {
    double s = 0.0;
    for (d = 0; d < D; ++d) {
      pd[d] = 0.0;
      for (i = 0; i < n; ++i) pd[d] += AT(draws, d, k * n + i);
      pd[d] /= (double)n;
    }
    for (d = 0; d < D; ++d) s = s + pd[d];
    mean[k] = s / (double)D;
    lo[k] = quantile_copy(pd, work, D, 0.025), hi[k] = quantile_copy(pd, work, D, 0.975);
  }
  if (g > 2 && banded) {
    for (k = 0; k < g; ++k) px[k] = grid[k], py[k] = lo[k];
    for (k = g; k-- > 0;) px[2 * g - 1 - k] = grid[k], py[2 * g - 1 - k] = hi[k];
    TRY_GOTO(datamunge_plot_polygon(pl, px, 2 * g, py, 2 * g, band, true));
    TRY_GOTO(datamunge_plot_line(pl, grid, g, mean, g, empty, kBlue, 2.0));
  } else {
    TRY_GOTO(datamunge_plot_segments(pl, grid, g, lo, g, grid, g, hi, g, kBlue, 3.0));
    TRY_GOTO(datamunge_plot_points(pl, grid, g, mean, g, empty, kInk, 6));
  }
  a = lo[0], b = hi[0], mmax = mean[0], mmin = mean[0];
  for (k = 1; k < g; ++k) {
    if (lo[k] < a) a = lo[k];
    if (b < hi[k]) b = hi[k];
    if (mmax < mean[k]) mmax = mean[k];
    if (mean[k] < mmin) mmin = mean[k];
  }
  datamunge_text_append(&t, datamunge_text_of("Partial dependence: "));
  datamunge_text_append(&t, name);
  TRY_GOTO(set_buffer(pl, DATAMUNGE_PLOT_TITLE, &t));
  datamunge_text_appendf(&t, "posterior mean and 95%% band; range of the mean %.3g", mmax - mmin);
  TRY_GOTO(set_buffer(pl, DATAMUNGE_PLOT_SUBTITLE, &t));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_X_LABEL, name));
  TRY_GOTO(datamunge_plot_set_text(pl, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Average prediction")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(pl), a - 0.08 * (b - a), b + 0.15 * (b - a)));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  datamunge_text_buffer_free(&t);
  return st;
}
