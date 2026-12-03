/** @file embedding_projector.c
 *  @brief Neighbour search, group agreement, power-iteration PCA view and the projector figure
 *         behind datamunge/stats/embedding_projector.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/embedding_projector.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "embedding: out of memory"); }

/** @brief Coordinate j of a point. */
static double coord(datamunge_cvec_f64 v, size_t j) { return v.data[(ptrdiff_t)j * v.stride]; }

/** @brief Nonempty, equal-dimension, finite points. */
static datamunge_status check_points(const datamunge_cvec_f64* X, size_t n) {
  if (n == 0 || X[0].size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: need nonempty points");
  for (size_t i = 0; i < n; ++i) {
    if (X[i].size != X[0].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: points must have equal dimension");
    for (size_t j = 0; j < X[i].size; ++j)
      if (!isfinite(coord(X[i], j))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: values must be finite");
  }
  return DATAMUNGE_OK;
}

/** @brief Distance between two points of equal dimension. */
static double distance(datamunge_cvec_f64 a, datamunge_cvec_f64 b, datamunge_stats_EmbeddingMetric m) {
  double s = 0, na = 0, nb = 0;
  for (size_t j = 0; j < a.size; ++j) {
    const double x = coord(a, j), y = coord(b, j);
    if (m == DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN)
      s += (x - y) * (x - y);
    else {
      s += x * y;
      na += x * x;
      nb += y * y;
    }
  }
  if (m == DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN) return sqrt(s);
  return na > 0 && nb > 0 ? 1 - s / sqrt(na * nb) : 2.0;
}

/** @brief Stable merge sort of @p idx (n entries) by key[idx] ascending; @p tmp is n scratch. */
static void sort_by_key(size_t* idx, size_t* tmp, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/** @brief Neighbours of already-validated points. */
static datamunge_status neighbours(const datamunge_cvec_f64* X, size_t n, size_t i, size_t k,
                                   datamunge_stats_EmbeddingMetric m, size_t* out) {
  if (i >= n || k >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding_neighbours: index or k out of range");
  size_t* idx = datamunge_alloc(n * sizeof *idx);
  size_t* tmp = datamunge_alloc(n * sizeof *tmp);
  double* d = datamunge_calloc(n, sizeof *d);
  if (!idx || !tmp || !d) {
    datamunge_free(idx);
    datamunge_free(tmp);
    datamunge_free(d);
    return no_memory();
  }
  size_t m_count = 0;
  for (size_t j = 0; j < n; ++j)
    if (j != i) {
      idx[m_count++] = j;
      d[j] = distance(X[i], X[j], m);
    }
  sort_by_key(idx, tmp, m_count, d);
  memcpy(out, idx, k * sizeof *out);
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(d);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_embedding_neighbours(const datamunge_cvec_f64* X, size_t n, size_t i, size_t k,
                                                     datamunge_stats_EmbeddingMetric m, size_t* out) {
  DATAMUNGE_TRY(check_points(X, n));
  return neighbours(X, n, i, k, m, out);
}

/** @brief Whether two texts hold the same bytes. */
static int text_equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

datamunge_status datamunge_stats_neighbour_agreement(const datamunge_cvec_f64* X, size_t n, const datamunge_text* g,
                                                    size_t ng, size_t k, datamunge_stats_EmbeddingMetric m,
                                                    double* out) {
  if (ng != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "neighbour_agreement: one group per point");
  if (k == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "neighbour_agreement: k must be positive");
  size_t same = 0;
  size_t* nb = n ? datamunge_alloc(k * sizeof *nb) : NULL;
  if (n && !nb) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    const datamunge_status st = datamunge_stats_embedding_neighbours(X, n, i, k, m, nb);
    if (st != DATAMUNGE_OK) {
      datamunge_free(nb);
      return st;
    }
    for (size_t c = 0; c < k; ++c) same += text_equal(g[nb[c]], g[i]);
  }
  datamunge_free(nb);
  *out = (double)same / (double)(n * k);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pca_projection(const datamunge_cvec_f64* X, size_t N, double* xs, double* ys,
                                               double* explained) {
  DATAMUNGE_TRY(check_points(X, N));
  const size_t D = X[0].size;
  if (N < 2 || D < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pca_projection: need at least two points of dimension two");
  double* mean = datamunge_calloc(D, sizeof *mean);
  double* C = datamunge_calloc(D * D, sizeof *C);
  double* v = datamunge_alloc(D * sizeof *v);
  double* w = datamunge_alloc(D * sizeof *w);
  if (!mean || !C || !v || !w) {
    datamunge_free(mean);
    datamunge_free(C);
    datamunge_free(v);
    datamunge_free(w);
    return no_memory();
  }
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j < D; ++j) mean[j] += coord(X[i], j) / (double)N;
  for (size_t i = 0; i < N; ++i)
    for (size_t a = 0; a < D; ++a)
      for (size_t b = 0; b < D; ++b)
        C[a * D + b] += (coord(X[i], a) - mean[a]) * (coord(X[i], b) - mean[b]) / (double)(N - 1);
  double trace = 0;
  for (size_t a = 0; a < D; ++a) trace += C[a * D + a];
  double held = 0;
  for (int c = 0; c < 2; ++c) {
    for (size_t j = 0; j < D; ++j) v[j] = 1.0 + 0.01 * (double)j; /* deterministic start */
    double lambda = 0;
    for (int it = 0; it < 1000; ++it) {
      for (size_t a = 0; a < D; ++a) w[a] = 0.0;
      for (size_t a = 0; a < D; ++a)
        for (size_t b = 0; b < D; ++b) w[a] += C[a * D + b] * v[b];
      double norm = 0;
      for (size_t j = 0; j < D; ++j) norm += w[j] * w[j];
      norm = sqrt(norm);
      if (norm == 0) break;
      double change = 0;
      for (size_t j = 0; j < D; ++j) {
        change += fabs(w[j] / norm - v[j]);
        v[j] = w[j] / norm;
      }
      lambda = norm;
      if (change < 1e-13) break;
    }
    size_t big = 0;
    for (size_t j = 1; j < D; ++j)
      if (fabs(v[big]) < fabs(v[j])) big = j;
    if (v[big] < 0)
      for (size_t j = 0; j < D; ++j) v[j] = -v[j];
    held += lambda;
    double* s = c == 0 ? xs : ys;
    for (size_t i = 0; i < N; ++i) {
      double t = 0;
      for (size_t j = 0; j < D; ++j) t += (coord(X[i], j) - mean[j]) * v[j];
      s[i] = t;
    }
    for (size_t a = 0; a < D; ++a)
      for (size_t b = 0; b < D; ++b) C[a * D + b] -= lambda * v[a] * v[b];
  }
  *explained = trace > 0 ? held / trace : 0.0;
  datamunge_free(mean);
  datamunge_free(C);
  datamunge_free(v);
  datamunge_free(w);
  return DATAMUNGE_OK;
}

/** @brief Index of the first smallest entry (by <). */
static size_t min_index(const double* x, size_t n) {
  size_t m = 0;
  for (size_t i = 1; i < n; ++i)
    if (x[i] < x[m]) m = i;
  return m;
}

/** @brief Index of the first largest entry (by <). */
static size_t max_index(const double* x, size_t n) {
  size_t m = 0;
  for (size_t i = 1; i < n; ++i)
    if (x[m] < x[i]) m = i;
  return m;
}

/** @brief max(v, 1e-12) as std::max. */
static double at_least_tiny(double v) { return v < 1e-12 ? 1e-12 : v; }

datamunge_status datamunge_stats_plot_embedding_projector(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* X,
                                                         size_t N,
                                                         const datamunge_stats_EmbeddingProjectorOptions* o) {
  DATAMUNGE_TRY(check_points(X, N));
  if (o->ngroups && o->ngroups != N)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_projector: one group per point");
  if (o->nnames && o->nnames != N)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_projector: one name per point");
  if (o->k == 0 || o->k >= N) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_projector: k must be in 1..N-1");
  for (size_t i = 0; i < o->nqueries; ++i)
    if (o->queries[i] >= N) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_projector: query out of range");
  datamunge_status st = DATAMUNGE_OK;
  datamunge_text_buffer sub = {0};
  const int pca = o->nx == 0;
  double* x = datamunge_alloc(N * sizeof *x);
  double* y = datamunge_alloc(N * sizeof *y);
  datamunge_cvec_f64* view = datamunge_alloc(N * sizeof *view);
  double* pairs = datamunge_alloc(2 * N * sizeof *pairs);
  size_t* nb = datamunge_alloc(o->k * sizeof *nb);
  double* seg = datamunge_alloc(4 * o->k * sizeof *seg);
  double* gx = datamunge_alloc(N * sizeof *gx);
  double* gy = datamunge_alloc(N * sizeof *gy);
  size_t* first = datamunge_alloc(N * sizeof *first);
  char* label = NULL;
  if (!x || !y || !view || !pairs || !nb || !seg || !gx || !gy || !first) {
    st = no_memory();
    goto done;
  }
  if (o->nx == 0 && o->ny == 0) {
    double explained = 0;
    st = datamunge_stats_pca_projection(X, N, x, y, &explained);
    if (st != DATAMUNGE_OK) goto done;
    datamunge_text_appendf(&sub, "PCA (%.1f%% of variance)", 100 * explained);
  } else {
    if (o->nx != N || o->ny != N) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_projector: one coordinate pair per point");
      goto done;
    }
    memcpy(x, o->x, N * sizeof *x);
    memcpy(y, o->y, N * sizeof *y);
    datamunge_text_append(&sub, o->method);
  }
  if (o->ngroups) {
    double high = 0, low = 0;
    for (size_t i = 0; i < N; ++i) {
      pairs[2 * i] = x[i];
      pairs[2 * i + 1] = y[i];
      view[i] = datamunge_cvec_f64_of(pairs + 2 * i, 2);
    }
    st = datamunge_stats_neighbour_agreement(X, N, o->groups, o->ngroups, o->k, o->metric, &high);
    if (st == DATAMUNGE_OK)
      st = datamunge_stats_neighbour_agreement(view, N, o->groups, o->ngroups, o->k, DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN,
                                               &low);
    if (st != DATAMUNGE_OK) goto done;
    datamunge_text_appendf(&sub, "; %zu-NN same group: %zu-D %.1f%%, 2-D %.1f%%", o->k, X[0].size, 100 * high, 100 * low);
  }
  /* Neighbour links first, so points sit on top. */
  for (size_t qi = 0; qi < o->nqueries; ++qi) {
    const size_t q = o->queries[qi];
    st = neighbours(X, N, q, o->k, o->metric, nb);
    if (st != DATAMUNGE_OK) goto done;
    double *x0 = seg, *y0 = seg + o->k, *x1 = seg + 2 * o->k, *y1 = seg + 3 * o->k;
    for (size_t c = 0; c < o->k; ++c) {
      x0[c] = x[q];
      y0[c] = y[q];
      x1[c] = x[nb[c]];
      y1[c] = y[nb[c]];
    }
    const datamunge_plot_RGB link = {100, 116, 139, 0.8};
    st = datamunge_plot_segments(p, x0, o->k, y0, o->k, x1, o->k, y1, o->k, link, 1.4);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (!o->ngroups) {
    st = datamunge_plot_points(p, x, N, y, N, datamunge_text_n(NULL, 0), datamunge_plot_class_color(0), 6);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    size_t norder = 0;
    for (size_t i = 0; i < N; ++i) {
      int seen = 0;
      for (size_t c = 0; c < norder && !seen; ++c) seen = text_equal(o->groups[first[c]], o->groups[i]);
      if (!seen) first[norder++] = i;
    }
    for (size_t c = 0; c < norder; ++c) {
      const datamunge_text group = o->groups[first[c]];
      size_t m = 0;
      for (size_t i = 0; i < N; ++i)
        if (text_equal(o->groups[i], group)) {
          gx[m] = x[i];
          gy[m] = y[i];
          ++m;
        }
      st = datamunge_plot_points(p, gx, m, gy, m, group, datamunge_plot_class_color(c), 6);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  for (size_t qi = 0; qi < o->nqueries; ++qi) {
    const size_t q = o->queries[qi];
    const datamunge_plot_RGB dark = {15, 23, 42, 1.0}, white = {255, 255, 255, 1.0};
    st = datamunge_plot_points(p, &x[q], 1, &y[q], 1, datamunge_text_n(NULL, 0), dark, 10);
    if (st == DATAMUNGE_OK) st = datamunge_plot_points(p, &x[q], 1, &y[q], 1, datamunge_text_n(NULL, 0), white, 5);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (o->nnames) {
    const double span = at_least_tiny(x[max_index(x, N)] - x[min_index(x, N)]);
    const datamunge_plot_RGB ink = {30, 41, 59, 1.0};
    for (size_t i = 0; i < N; ++i) {
      st = datamunge_plot_text(p, x[i] + 0.02 * span, y[i], o->names[i], ink, 12, 0.0);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  /* Room for names on the right and for the legend above the points (min: first smallest,
   * max: last largest, as std::minmax_element). */
  {
    size_t xl = 0, xh = 0, yl = 0, yh = 0;
    for (size_t i = 1; i < N; ++i) {
      if (x[i] < x[xl]) xl = i;
      if (!(x[i] < x[xh])) xh = i;
      if (y[i] < y[yl]) yl = i;
      if (!(y[i] < y[yh])) yh = i;
    }
    const double sx = at_least_tiny(x[xh] - x[xl]), sy = at_least_tiny(y[yh] - y[yl]);
    datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
    st = datamunge_plot_PlotSettings_set_x_limits(settings, x[xl] - 0.06 * sx, x[xh] + 0.16 * sx);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(settings, y[yl] - 0.08 * sy, y[yh] + 0.4 * sy);
    if (st != DATAMUNGE_OK) goto done;
  }
  const size_t label_size = sub.size;
  st = datamunge_text_take(&sub, &label);
  if (st != DATAMUNGE_OK) {
    st = no_memory();
    goto done;
  }
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title);
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(label, label_size));
  for (int axis = 0; axis < 2 && st == DATAMUNGE_OK; ++axis) {
    datamunge_text_buffer b = {0};
    char* text = NULL;
    if (pca)
      datamunge_text_append(&b, datamunge_text_of(axis == 0 ? "component 1" : "component 2"));
    else {
      datamunge_text_append(&b, o->method);
      datamunge_text_append(&b, datamunge_text_of(axis == 0 ? " 1" : " 2"));
    }
    const size_t text_size = b.size;
    if (datamunge_text_take(&b, &text) != DATAMUNGE_OK) {
      st = no_memory();
      break;
    }
    st = datamunge_plot_set_text(p, axis == 0 ? DATAMUNGE_PLOT_X_LABEL : DATAMUNGE_PLOT_Y_LABEL, datamunge_text_n(text, text_size));
    datamunge_free(text);
  }
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(label);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(view);
  datamunge_free(pairs);
  datamunge_free(nb);
  datamunge_free(seg);
  datamunge_free(gx);
  datamunge_free(gy);
  datamunge_free(first);
  return st;
}
