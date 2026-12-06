/** @file laplacian_eigenmaps.c
 *  @brief Heat-kernel k-NN graph, symmetric normalized Laplacian and its Jacobi spectrum behind
 *         datamunge/stats/laplacian_eigenmaps.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/laplacian_eigenmaps.h>
#include <math.h>
#include <string.h>

/** @brief Reports a failed workspace allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "LaplacianEigenmaps: out of memory");
}

datamunge_stats_LaplacianEigenmapsOptions datamunge_stats_laplacian_eigenmaps_defaults(void) {
  datamunge_stats_LaplacianEigenmapsOptions o = {2, 10, 1.0};
  return o;
}

void datamunge_stats_LaplacianEigenmapsResult_free(datamunge_stats_LaplacianEigenmapsResult* r) {
  if (!r) return;
  datamunge_free(r->kept_rows);
  datamunge_free(r->eigenvalues);
  datamunge_free(r->embedding);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_laplacian_eigenmaps_check(size_t features,
                                                           const datamunge_stats_LaplacianEigenmapsOptions* o) {
  if (features == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: feature_columns must not be empty");
  if (!o)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: missing options");
  if (o->n_components == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: n_components must be at least 1");
  if (o->n_neighbors < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: n_neighbors must be at least 2");
  if (o->heat_kernel_t <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: heat_kernel_t must be positive");
  return DATAMUNGE_OK;
}

/** @brief Stable bottom-up merge sort of @p idx (n entries) by key[idx] ascending; @p tmp is n scratch. */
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

datamunge_status datamunge_stats_laplacian_eigenmaps_fit(const double* const* values, const uint8_t* const* valid,
                                                         size_t p, size_t nrows,
                                                         const datamunge_stats_LaplacianEigenmapsOptions* o,
                                                         datamunge_stats_LaplacianEigenmapsResult* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: missing result");
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_laplacian_eigenmaps_check(p, o));
  if (nrows > (size_t)PTRDIFF_MAX / sizeof(size_t) || p > (size_t)PTRDIFF_MAX / sizeof(*values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LaplacianEigenmaps: input exceeds storage capacity");
  if (nrows) {
    if (!values)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: missing feature values");
    for (size_t j = 0; j < p; ++j)
      if (!values[j])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps: missing feature values");
  }
  size_t* kept = datamunge_alloc(nrows * sizeof *kept);
  if (!kept) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int ok = 1;
    for (size_t j = 0; j < p && ok; ++j)
      if (valid && valid[j] && !valid[j][i]) ok = 0;
    if (ok) kept[n++] = i;
  }
  if (n <= o->n_neighbors) {
    datamunge_free(kept);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LaplacianEigenmaps: not enough complete observations for the requested n_neighbors");
  }
  if (o->n_components >= n) {
    datamunge_free(kept);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LaplacianEigenmaps: n_components must be less than the number of complete observations");
  }
  const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n > capacity / n || p > capacity / n) {
    datamunge_free(kept);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LaplacianEigenmaps: dense workspace exceeds storage capacity");
  }
  const size_t k = o->n_components;
  datamunge_status st = DATAMUNGE_OK;
  double* X = datamunge_alloc(n * p * sizeof *X);
  double* D2 = datamunge_calloc(n * n, sizeof *D2);
  unsigned char* adjacent = datamunge_calloc(n * n, 1);
  size_t* others = datamunge_alloc(n * sizeof *others);
  size_t* tmp = datamunge_alloc(n * sizeof *tmp);
  double* W = datamunge_calloc(n * n, sizeof *W);
  double* inv_sqrt_degree = datamunge_alloc(n * sizeof *inv_sqrt_degree);
  double* L = datamunge_calloc(n * n, sizeof *L);
  double* evals = datamunge_alloc(n * sizeof *evals);
  double* evecs = datamunge_alloc(n * n * sizeof *evecs);
  double* eigenvalues = datamunge_alloc(k * sizeof *eigenvalues);
  double* embedding = datamunge_alloc(n * k * sizeof *embedding);
  if (!X || !D2 || !adjacent || !others || !tmp || !W || !inv_sqrt_degree || !L || !evals || !evecs ||
      !eigenvalues || !embedding) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) X[i * p + j] = values[j][kept[i]];

  /* Full pairwise squared Euclidean distances. */
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      double sum = 0.0;
      for (size_t c = 0; c < p; ++c) {
        const double d = X[i * p + c] - X[j * p + c];
        sum += d * d;
      }
      D2[i * n + j] = sum;
      D2[j * n + i] = sum;
    }

  /* Symmetric k-NN adjacency (ties at the boundary go to the lower index). */
  for (size_t i = 0; i < n; ++i) {
    size_t m = 0;
    for (size_t j = 0; j < n; ++j)
      if (j != i) others[m++] = j;
    sort_by_key(others, tmp, m, D2 + i * n);
    for (size_t c = 0; c < o->n_neighbors; ++c) {
      const size_t j = others[c];
      adjacent[i * n + j] = 1;
      adjacent[j * n + i] = 1;
    }
  }

  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      if (!adjacent[i * n + j]) continue;
      const double w = exp(-D2[i * n + j] / o->heat_kernel_t);
      W[i * n + j] = w;
      W[j * n + i] = w;
    }

  for (size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) sum += W[i * n + j];
    if (sum <= 0.0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LaplacianEigenmaps: isolated point in neighbor graph; increase n_neighbors or heat_kernel_t");
      goto done;
    }
    inv_sqrt_degree[i] = 1.0 / sqrt(sum);
  }

  /* L_sym = I - D^{-1/2} W D^{-1/2}. */
  for (size_t i = 0; i < n; ++i) {
    L[i * n + i] = 1.0;
    for (size_t j = i + 1; j < n; ++j) {
      const double v = -W[i * n + j] * inv_sqrt_degree[i] * inv_sqrt_degree[j];
      L[i * n + j] = v;
      L[j * n + i] = v;
    }
  }

  st = datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(L, n, n), 1e-12, 100, evals,
                                         datamunge_mat_f64_of(evecs, n, n));
  if (st != DATAMUNGE_OK) goto done;

  /* Descending spectrum: skip the trivial smallest (index n-1), take the k before it. */
  for (size_t c = 0; c < k; ++c) {
    const size_t idx = n - 2 - c;
    eigenvalues[c] = evals[idx];
    for (size_t i = 0; i < n; ++i) embedding[i * k + c] = evecs[i * n + idx] * inv_sqrt_degree[i];
  }
  out->kept_rows = kept;
  out->observations = n;
  out->eigenvalues = eigenvalues;
  out->n_components = k;
  out->embedding = embedding;
  kept = NULL;
  eigenvalues = NULL;
  embedding = NULL;
done:
  datamunge_free(kept);
  datamunge_free(X);
  datamunge_free(D2);
  datamunge_free(adjacent);
  datamunge_free(others);
  datamunge_free(tmp);
  datamunge_free(W);
  datamunge_free(inv_sqrt_degree);
  datamunge_free(L);
  datamunge_free(evals);
  datamunge_free(evecs);
  datamunge_free(eigenvalues);
  datamunge_free(embedding);
  return st;
}

/* ------------------------------------------------------------------ plots */

/** @brief Bytewise ordering of two texts (as std::string's operator<). */
static int text_less(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  return c < 0 || (c == 0 && a.size < b.size);
}

/** @brief Whether two texts hold the same bytes. */
static int text_equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Stable merge sort of @p idx (n entries) by labels[idx]; @p tmp is n scratch. */
static void sort_by_label(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = text_less(labels[idx[b]], labels[idx[a]]) ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/** @brief Entry (i, j) of a view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief "Dim<k>" into a 32-byte buffer. */
static datamunge_text dim_label(char* buf, size_t k) {
  datamunge_text_snprintf(buf, 32, "Dim%zu", k + 1);
  return datamunge_text_of(buf);
}

datamunge_status datamunge_stats_laplacian_eigenmaps_plot(datamunge_plot_PlotBuilder* p,
                                                          datamunge_cmat_f64 embedding, size_t dx, size_t dy,
                                                          const datamunge_text* labels, size_t nlabels) {
  const size_t n = embedding.rows;
  if (dx >= embedding.cols || dy >= embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "LaplacianEigenmaps::plot_embedding dimension index out of range");
  if ((labels && nlabels != n) || (!labels && nlabels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LaplacianEigenmaps::plot_embedding: group_labels must have one entry per fitted observation");
  if (!p || !p->vt || (n && !embedding.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LaplacianEigenmaps::plot_embedding: missing plot or coordinates");
  double* xs = datamunge_calloc(n, sizeof *xs);
  double* ys = datamunge_calloc(n, sizeof *ys);
  size_t* idx = labels ? datamunge_calloc(n, sizeof *idx) : NULL;
  size_t* tmp = labels ? datamunge_calloc(n, sizeof *tmp) : NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!xs || !ys || (labels && (!idx || !tmp))) {
    st = no_memory();
    goto done;
  }
  if (!labels) {
    for (size_t i = 0; i < n; ++i) {
      xs[i] = at(embedding, i, dx);
      ys[i] = at(embedding, i, dy);
    }
    const datamunge_plot_RGB* palette = NULL;
    (void)datamunge_plot_class_palette(&palette);
    st = datamunge_plot_points(p, xs, n, ys, n, datamunge_text_n(NULL, 0), palette[0], 4.0);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    sort_by_label(idx, tmp, n, labels);
    size_t g = 0;
    for (size_t s = 0; s < n; ++s) {
      if (s > 0 && text_equal(labels[idx[s]], labels[idx[s - 1]])) continue;
      const datamunge_text group = labels[idx[s]];
      size_t m = 0;
      for (size_t i = 0; i < n; ++i) {
        if (!text_equal(labels[i], group)) continue;
        xs[m] = at(embedding, i, dx);
        ys[m] = at(embedding, i, dy);
        ++m;
      }
      st = datamunge_plot_points(p, xs, m, ys, m, group, datamunge_plot_class_color(g), 4.0);
      if (st == DATAMUNGE_OK) st = datamunge_plot_marker(p, datamunge_plot_class_marker(g));
      if (st != DATAMUNGE_OK) goto done;
      ++g;
    }
  }
  {
    char bx[32], by[32];
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Laplacian Eigenmaps"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, dim_label(bx, dx));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, dim_label(by, dy));
  }
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}
