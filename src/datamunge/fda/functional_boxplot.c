/** @file functional_boxplot.c
 *  @brief Modified band depth, functional boxplots and their plot (C port of functional_boxplot.cpp).
 */
#include <datamunge/fda/functional_boxplot.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <string.h>

/** @brief Element (i, t) of a curve matrix. */
static double at(datamunge_cmat_f64 X, size_t i, size_t t) {
  return X.data[(ptrdiff_t)i * X.row_stride + (ptrdiff_t)t * X.col_stride];
}

/** @brief Stable merge sort of indices by key: ascending (descending != 0: descending). */
static void sort_indices(size_t* idx, size_t* tmp, size_t n, const double* key, int descending) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n;
      size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) {
        /* Take from the right run only when it is strictly before the left element. */
        const int right_first = descending ? key[idx[b]] > key[idx[a]] : key[idx[b]] < key[idx[a]];
        tmp[k++] = right_first ? idx[b++] : idx[a++];
      }
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

datamunge_status datamunge_fda_modified_band_depth(datamunge_cmat_f64 X, double* depth) {
  const size_t n = X.rows, m = X.cols;
  double *acc, *col, *rank;
  size_t *idx, *tmp;
  size_t t, i;
  double nd, pairs;
  if (n < 2 || m == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "modified_band_depth: need at least two curves and one grid point");
  acc = (double*)datamunge_calloc(n, sizeof *acc);
  col = (double*)datamunge_alloc(n * sizeof *col);
  rank = (double*)datamunge_alloc(n * sizeof *rank);
  idx = (size_t*)datamunge_alloc(n * sizeof *idx);
  tmp = (size_t*)datamunge_alloc(n * sizeof *tmp);
  if (!acc || !col || !rank || !idx || !tmp) {
    datamunge_free(acc), datamunge_free(col), datamunge_free(rank), datamunge_free(idx), datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "modified_band_depth: out of memory");
  }
  nd = (double)n;
  for (t = 0; t < m; ++t) {
    for (i = 0; i < n; ++i) col[i] = at(X, i, t), idx[i] = i;
    sort_indices(idx, tmp, n, col, 0);
    for (i = 0; i < n;) {
      size_t j = i, q;
      while (j + 1 < n && col[idx[j + 1]] == col[idx[i]]) ++j;
      for (q = i; q <= j; ++q) rank[idx[q]] = 0.5 * (double)(i + j) + 1.0;
      i = j + 1;
    }
    for (i = 0; i < n; ++i) acc[i] += (rank[i] - 1.0) * (nd - rank[i]);
  }
  pairs = nd * (nd - 1.0) / 2.0;
  for (i = 0; i < n; ++i) depth[i] = (acc[i] / (double)m + nd - 1.0) / pairs;
  datamunge_free(acc), datamunge_free(col), datamunge_free(rank), datamunge_free(idx), datamunge_free(tmp);
  return DATAMUNGE_OK;
}

void datamunge_fda_FunctionalBoxplot_clear(datamunge_fda_FunctionalBoxplot* b) {
  if (!b) return;
  datamunge_free(b->depth);
  datamunge_free(b->central);
  datamunge_free(b->central_lower);
  datamunge_free(b->central_upper);
  datamunge_free(b->fence_lower);
  datamunge_free(b->fence_upper);
  datamunge_free(b->whisker_lower);
  datamunge_free(b->whisker_upper);
  datamunge_free(b->outliers);
  memset(b, 0, sizeof *b);
}

datamunge_status datamunge_fda_functional_boxplot(datamunge_cmat_f64 X, double factor, double fraction,
                                                 datamunge_fda_FunctionalBoxplot* out) {
  const size_t n = X.rows, m = X.cols;
  datamunge_fda_FunctionalBoxplot b;
  size_t *order = NULL, *tmp = NULL;
  size_t keep, i, t, k;
  datamunge_status st;
  double kc;
  memset(out, 0, sizeof *out);
  if (!(factor >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "functional_boxplot: factor must be nonnegative");
  if (!(fraction > 0 && fraction <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "functional_boxplot: central_fraction must be in (0, 1]");
  if (n < 2 || m == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "modified_band_depth: need at least two curves and one grid point");
  memset(&b, 0, sizeof b);
  b.curve_count = n;
  b.grid_size = m;
  kc = ceil(fraction * (double)n);
  keep = (size_t)kc;
  if (keep < 1) keep = 1;
  b.depth = (double*)datamunge_alloc(n * sizeof(double));
  b.central = (size_t*)datamunge_alloc(keep * sizeof(size_t));
  b.central_lower = (double*)datamunge_alloc(m * sizeof(double));
  b.central_upper = (double*)datamunge_alloc(m * sizeof(double));
  b.fence_lower = (double*)datamunge_alloc(m * sizeof(double));
  b.fence_upper = (double*)datamunge_alloc(m * sizeof(double));
  b.whisker_lower = (double*)datamunge_alloc(m * sizeof(double));
  b.whisker_upper = (double*)datamunge_alloc(m * sizeof(double));
  b.outliers = (size_t*)datamunge_alloc(n * sizeof(size_t));
  order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!b.depth || !b.central || !b.central_lower || !b.central_upper || !b.fence_lower || !b.fence_upper ||
      !b.whisker_lower || !b.whisker_upper || !b.outliers || !order || !tmp) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "functional_boxplot: out of memory");
    goto fail;
  }
  st = datamunge_fda_modified_band_depth(X, b.depth);
  if (st != DATAMUNGE_OK) goto fail;
  for (i = 0; i < n; ++i) order[i] = i;
  sort_indices(order, tmp, n, b.depth, 1);
  b.median = order[0];
  /* keep <= n since fraction <= 1. Sort the (distinct) central indices ascending. */
  for (k = 0; k < keep; ++k) b.central[k] = order[k];
  for (k = 1; k < keep; ++k) {
    size_t v = b.central[k], j = k;
    while (j > 0 && b.central[j - 1] > v) b.central[j] = b.central[j - 1], --j;
    b.central[j] = v;
  }
  b.n_central = keep;
  for (t = 0; t < m; ++t) b.central_lower[t] = 1e300, b.central_upper[t] = -1e300;
  for (k = 0; k < keep; ++k) {
    const size_t r = b.central[k];
    for (t = 0; t < m; ++t) {
      const double v = at(X, r, t);
      b.central_lower[t] = v < b.central_lower[t] ? v : b.central_lower[t];
      b.central_upper[t] = b.central_upper[t] < v ? v : b.central_upper[t];
    }
  }
  for (t = 0; t < m; ++t) {
    const double rr = b.central_upper[t] - b.central_lower[t];
    b.fence_lower[t] = b.central_lower[t] - factor * rr, b.fence_upper[t] = b.central_upper[t] + factor * rr;
  }
  for (t = 0; t < m; ++t) b.whisker_lower[t] = 1e300, b.whisker_upper[t] = -1e300;
  for (i = 0; i < n; ++i) {
    int outside = 0;
    for (t = 0; t < m && !outside; ++t) outside = at(X, i, t) < b.fence_lower[t] || at(X, i, t) > b.fence_upper[t];
    if (outside) {
      b.outliers[b.n_outliers++] = i;
      continue;
    }
    for (t = 0; t < m; ++t) {
      const double v = at(X, i, t);
      b.whisker_lower[t] = v < b.whisker_lower[t] ? v : b.whisker_lower[t];
      b.whisker_upper[t] = b.whisker_upper[t] < v ? v : b.whisker_upper[t];
    }
  }
  datamunge_free(order);
  datamunge_free(tmp);
  *out = b;
  return DATAMUNGE_OK;
fail:
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_fda_FunctionalBoxplot_clear(&b);
  return st;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

datamunge_status datamunge_fda_plot_functional_boxplot(datamunge_plot_PlotBuilder* p, const double* grid, size_t ngrid,
                                                      datamunge_cmat_f64 X, double factor) {
  datamunge_fda_FunctionalBoxplot b;
  const size_t n = X.rows, m = X.cols;
  double *y = NULL, *px = NULL, *py = NULL;
  datamunge_text_buffer list = {0};
  char *subtitle = NULL, label[32];
  datamunge_status st;
  size_t i, t, q, o;
  double lo = 1e300, hi = -1e300;
  const datamunge_text none = datamunge_text_n(NULL, 0);
  if (ngrid != X.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_functional_boxplot: one grid point per column");
  DATAMUNGE_TRY(datamunge_fda_functional_boxplot(X, factor, 0.5, &b));
  y = (double*)datamunge_alloc(m * sizeof(double));
  px = (double*)datamunge_alloc(2 * m * sizeof(double));
  py = (double*)datamunge_alloc(2 * m * sizeof(double));
  if (!y || !px || !py) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_functional_boxplot: out of memory");
    goto done;
  }
#define ROW(r) \
  for (t = 0; t < m; ++t) y[t] = at(X, (r), t)
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  for (i = 0, o = 0; i < n; ++i) {
    while (o < b.n_outliers && b.outliers[o] < i) ++o;
    if (o < b.n_outliers && b.outliers[o] == i) continue;
    ROW(i);
    CHECK(datamunge_plot_line(p, grid, m, y, m, none, rgb(148, 163, 184, 0.45), 0.8));
  }
  for (t = 0; t < m; ++t) {
    px[t] = grid[t], px[m + t] = grid[m - 1 - t];
    py[t] = b.central_upper[t], py[m + t] = b.central_lower[m - 1 - t];
  }
  CHECK(datamunge_plot_polygon(p, px, 2 * m, py, 2 * m, rgb(147, 51, 234, 0.25), true));
  CHECK(datamunge_plot_line(p, grid, m, b.central_upper, m, datamunge_text_of("central 50% region"),
                            rgb(126, 34, 206, 1.0), 1.4));
  CHECK(datamunge_plot_line(p, grid, m, b.central_lower, m, none, rgb(126, 34, 206, 1.0), 1.4));
  CHECK(datamunge_plot_line(p, grid, m, b.whisker_upper, m, datamunge_text_of("whiskers"), rgb(37, 99, 235, 1.0), 1.6));
  CHECK(datamunge_plot_line(p, grid, m, b.whisker_lower, m, none, rgb(37, 99, 235, 1.0), 1.6));
  ROW(b.median);
  CHECK(datamunge_plot_line(p, grid, m, y, m, datamunge_text_of("median (deepest) curve"), rgb(17, 24, 39, 1.0), 2.6));
  for (q = 0; q < b.n_outliers; ++q) {
    size_t where = 0;
    double worst = -1e300;
    i = b.outliers[q];
    ROW(i);
    CHECK(datamunge_plot_line(p, grid, m, y, m, q == 0 ? datamunge_text_of("outliers") : none, rgb(220, 38, 38, 1.0),
                              1.8));
    /* Label at the grid point where the curve is furthest outside its fence. */
    for (t = 0; t < m; ++t) {
      const double a = b.fence_lower[t] - y[t], c = y[t] - b.fence_upper[t];
      const double e = a < c ? c : a;
      if (e > worst) worst = e, where = t;
    }
    datamunge_text_snprintf(label, sizeof label, " %zu", i + 1);
    CHECK(datamunge_plot_text(p, grid[where], y[where], datamunge_text_of(label), rgb(153, 27, 27, 1.0), 12.0, 0.0));
    datamunge_text_appendf(&list, "%s%zu", q ? ", " : "", i + 1);
  }
  for (i = 0; i < n; ++i)
    for (t = 0; t < m; ++t) {
      const double v = at(X, i, t);
      lo = v < lo ? v : lo;
      hi = hi < v ? v : hi;
    }
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo + 1e-12),
                                                 hi + 0.35 * (hi - lo + 1e-12)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Functional boxplot")));
  {
    datamunge_text_buffer s = {0};
    datamunge_text_appendf(&s, "%zu curves; median curve %zu; %zu outlier(s)%s%s", n, b.median + 1, b.n_outliers,
                           b.n_outliers ? ": " : "", list.data ? list.data : "");
    st = datamunge_text_take(&s, &subtitle);
    if (st != DATAMUNGE_OK) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_functional_boxplot: out of memory");
      goto done;
    }
  }
  if (list.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_functional_boxplot: out of memory");
    goto done;
  }
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("t")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("curve value")));
  st = DATAMUNGE_OK;
#undef ROW
#undef CHECK
done:
  datamunge_free(subtitle);
  datamunge_text_buffer_free(&list);
  datamunge_free(y);
  datamunge_free(px);
  datamunge_free(py);
  datamunge_fda_FunctionalBoxplot_clear(&b);
  return st;
}
