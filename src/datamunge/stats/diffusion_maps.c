/** @file diffusion_maps.c
 *  @brief Dense Gaussian kernel, alpha degree correction, symmetric Markov spectrum and optional
 *         capture of every intermediate matrix behind datamunge/stats/diffusion_maps.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/diffusion_maps.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "DiffusionMaps: out of memory"); }

datamunge_stats_DiffusionMapsOptions datamunge_stats_diffusion_maps_defaults(void) {
  datamunge_stats_DiffusionMapsOptions o = {2, 1.0, 0.5, 1.0};
  return o;
}

void datamunge_stats_DiffusionMapsResult_free(datamunge_stats_DiffusionMapsResult* r) {
  if (!r) return;
  datamunge_free(r->kept_rows);
  datamunge_free(r->eigenvalues);
  datamunge_free(r->embedding);
  datamunge_free(r->squared_distances);
  datamunge_free(r->kernel);
  datamunge_free(r->kernel_degrees);
  datamunge_free(r->normalized_kernel);
  datamunge_free(r->degrees);
  datamunge_free(r->stationary);
  datamunge_free(r->transition);
  datamunge_free(r->symmetric);
  datamunge_free(r->right_eigenvectors);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_diffusion_maps_check(size_t features, const datamunge_stats_DiffusionMapsOptions* o) {
  if (features == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: feature_columns must not be empty");
  if (o->n_components == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: n_components must be at least 1");
  if (!isfinite(o->heat_kernel_epsilon) || o->heat_kernel_epsilon <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: heat_kernel_epsilon must be positive");
  if (!isfinite(o->alpha) || o->alpha < 0.0 || o->alpha > 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: alpha must be in [0, 1]");
  if (!isfinite(o->diffusion_time) || o->diffusion_time < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: diffusion_time must be finite and nonnegative");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_diffusion_maps_fit(const double* const* values, const uint8_t* const* valid, size_t p,
                                                    size_t nrows, const datamunge_stats_DiffusionMapsOptions* o,
                                                    int capture, size_t cap, datamunge_stats_DiffusionMapsResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_diffusion_maps_check(p, o));
  size_t* kept = datamunge_alloc((nrows ? nrows : 1) * sizeof *kept);
  if (!kept) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int ok = 1;
    for (size_t j = 0; j < p && ok; ++j)
      if (valid && valid[j] && !valid[j][i]) ok = 0;
    if (ok) kept[n++] = i;
  }
  out->kept_rows = kept;
  out->observations = n;
  datamunge_status st = DATAMUNGE_OK;
  const size_t k = o->n_components;
  /* One (trivial) mode is always discarded, so n_components usable modes are needed beyond it. */
  if (n < 3 || k >= n - 1) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "DiffusionMaps: n_components must be less than (number of complete observations - 1)");
    goto fail;
  }
  {
    const size_t max_size = (size_t)PTRDIFF_MAX / sizeof(double);
    if ((cap && n > cap) || n > max_size / n || n > max_size / p) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "DiffusionMaps: dense observation/capacity limit");
      goto fail;
    }
  }
  double* X = datamunge_alloc(n * p * sizeof *X);
  double* D2 = datamunge_calloc(n * n, sizeof *D2);
  double* K = datamunge_alloc(n * n * sizeof *K);
  unsigned char* seen = datamunge_calloc(n, 1);
  size_t* frontier = datamunge_alloc(n * sizeof *frontier);
  double* q = datamunge_alloc(n * sizeof *q);
  double* qa = datamunge_alloc(n * sizeof *qa);
  double* Kp = datamunge_alloc(n * n * sizeof *Kp);
  double* d = datamunge_alloc(n * sizeof *d);
  double* sqrt_d = datamunge_alloc(n * sizeof *sqrt_d);
  double* Psym = datamunge_alloc(n * n * sizeof *Psym);
  double* evals = datamunge_alloc(n * sizeof *evals);
  double* evecs = datamunge_alloc(n * n * sizeof *evecs);
  double* embedding = datamunge_alloc(n * k * sizeof *embedding);
  if (!X || !D2 || !K || !seen || !frontier || !q || !qa || !Kp || !d || !sqrt_d || !Psym || !evals || !evecs ||
      !embedding) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      X[i * p + j] = values[j][kept[i]];
      if (!isfinite(X[i * p + j])) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DiffusionMaps: features must be finite");
        goto done;
      }
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      double sum = 0.0;
      for (size_t c = 0; c < p; ++c) {
        const double diff = X[i * p + c] - X[j * p + c];
        sum += diff * diff;
      }
      if (!isfinite(sum)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "DiffusionMaps: squared distance overflow");
        goto done;
      }
      D2[i * n + j] = sum;
      D2[j * n + i] = sum;
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) K[i * n + j] = exp(-D2[i * n + j] / o->heat_kernel_epsilon);

  /* Underflow can split the graph; a single discarded mode then need not be constant. */
  {
    size_t count = 1;
    frontier[0] = 0;
    seen[0] = 1;
    for (size_t u = 0; u < count; ++u)
      for (size_t j = 0; j < n; ++j)
        if (!seen[j] && K[frontier[u] * n + j] > 0) {
          seen[j] = 1;
          frontier[count++] = j;
        }
    if (count != n) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "DiffusionMaps: floating-point kernel is disconnected");
      goto done;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) sum += K[i * n + j];
    q[i] = sum;
  }
  for (size_t i = 0; i < n; ++i) qa[i] = pow(q[i], o->alpha);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) Kp[i * n + j] = K[i * n + j] / (qa[i] * qa[j]);
  for (size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) sum += Kp[i * n + j];
    d[i] = sum;
  }
  for (size_t i = 0; i < n; ++i) sqrt_d[i] = sqrt(d[i]);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) Psym[i * n + j] = Kp[i * n + j] / (sqrt_d[i] * sqrt_d[j]);

  st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(Psym, n, n), evals, datamunge_mat_f64_of(evecs, n, n));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    if (evals[i] < -128.0 * (double)n * DBL_EPSILON) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "DiffusionMaps: materially negative Gaussian spectrum");
      goto done;
    }
    evals[i] = 0.0 < evals[i] ? evals[i] : 0.0;
  }
  for (size_t c = 0; c < k; ++c) {
    const size_t e = c + 1;
    const double scale = pow(evals[e], o->diffusion_time);
    for (size_t i = 0; i < n; ++i) embedding[i * k + c] = scale * (evecs[i * n + e] / sqrt_d[i]);
  }
  if (capture) {
    double* stationary = datamunge_alloc(n * sizeof *stationary);
    double* transition = datamunge_alloc(n * n * sizeof *transition);
    double* right = datamunge_alloc(n * n * sizeof *right);
    if (!stationary || !transition || !right) {
      datamunge_free(stationary);
      datamunge_free(transition);
      datamunge_free(right);
      st = no_memory();
      goto done;
    }
    double total = 0;
    for (size_t i = 0; i < n; ++i) total += d[i];
    for (size_t i = 0; i < n; ++i) {
      stationary[i] = d[i] / total;
      for (size_t j = 0; j < n; ++j) {
        transition[i * n + j] = Kp[i * n + j] / d[i];
        right[i * n + j] = evecs[i * n + j] / sqrt_d[i];
      }
    }
    out->squared_distances = D2;
    out->kernel = K;
    out->kernel_degrees = q;
    out->normalized_kernel = Kp;
    out->degrees = d;
    out->symmetric = Psym;
    out->stationary = stationary;
    out->transition = transition;
    out->right_eigenvectors = right;
    D2 = K = q = Kp = d = Psym = NULL;
  }
  out->eigenvalues = evals;
  out->n_components = k;
  out->embedding = embedding;
  evals = embedding = NULL;
done:
  datamunge_free(X);
  datamunge_free(D2);
  datamunge_free(K);
  datamunge_free(seen);
  datamunge_free(frontier);
  datamunge_free(q);
  datamunge_free(qa);
  datamunge_free(Kp);
  datamunge_free(d);
  datamunge_free(sqrt_d);
  datamunge_free(Psym);
  datamunge_free(evals);
  datamunge_free(evecs);
  datamunge_free(embedding);
  if (st == DATAMUNGE_OK) return st;
fail:
  datamunge_stats_DiffusionMapsResult_free(out);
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
static double view_at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief How embedding_plot() labels and checks a figure. */
typedef struct EmbeddingPlotStyle {
  const char* title;       /**< Plot title. */
  const char* range_error; /**< OUT_OF_RANGE message for a bad component. */
  const char* label_error; /**< INVALID_ARGUMENT message for a label count mismatch. */
  const char* axis_format; /**< Axis label format taking the 1-based component (%zu) and, when
                            *   the plot has shares, the component's percentage (%f). */
  const char* ungrouped;   /**< Label of the ungrouped layer. */
  int markers;             /**< Whether groups also get the class marker shapes. */
} EmbeddingPlotStyle;

/** @brief Scatter of columns cx, cy of @p m: one layer, or one per sorted distinct label. */
static datamunge_status embedding_plot(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 m, size_t cx, size_t cy,
                                       const datamunge_text* labels, size_t nlabels, const EmbeddingPlotStyle* style,
                                       const double* share) {
  const size_t n = m.rows;
  if (cx >= m.cols || cy >= m.cols) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s", style->range_error);
  if (labels && nlabels != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", style->label_error);
  const size_t cap = n ? n : 1;
  double* xs = datamunge_alloc(cap * sizeof *xs);
  double* ys = datamunge_alloc(cap * sizeof *ys);
  size_t* idx = datamunge_alloc(cap * sizeof *idx);
  size_t* tmp = datamunge_alloc(cap * sizeof *tmp);
  datamunge_status st = DATAMUNGE_OK;
  if (!xs || !ys || !idx || !tmp) {
    st = no_memory();
    goto done;
  }
  if (!labels) {
    for (size_t i = 0; i < n; ++i) {
      xs[i] = view_at(m, i, cx);
      ys[i] = view_at(m, i, cy);
    }
    st = datamunge_plot_points(p, xs, n, ys, n, datamunge_text_of(style->ungrouped), datamunge_plot_class_color(0), 4.0);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    sort_by_label(idx, tmp, n, labels);
    size_t g = 0;
    for (size_t s = 0; s < n; ++s) {
      if (s > 0 && text_equal(labels[idx[s]], labels[idx[s - 1]])) continue;
      const datamunge_text group = labels[idx[s]];
      size_t k = 0;
      for (size_t i = 0; i < n; ++i) {
        if (!text_equal(labels[i], group)) continue;
        xs[k] = view_at(m, i, cx);
        ys[k] = view_at(m, i, cy);
        ++k;
      }
      st = datamunge_plot_points(p, xs, k, ys, k, group, datamunge_plot_class_color(g), 4.0);
      if (st == DATAMUNGE_OK && style->markers) st = datamunge_plot_marker(p, datamunge_plot_class_marker(g));
      if (st != DATAMUNGE_OK) goto done;
      ++g;
    }
  }
  {
    char bx[64], by[64];
    datamunge_text_snprintf(bx, sizeof bx, style->axis_format, cx + 1, share ? share[cx] * 100.0 : 0.0);
    datamunge_text_snprintf(by, sizeof by, style->axis_format, cy + 1, share ? share[cy] * 100.0 : 0.0);
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(style->title));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(bx));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(by));
  }
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_stats_diffusion_maps_plot(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 embedding,
                                                     size_t dimension_x, size_t dimension_y,
                                                     const datamunge_text* labels, size_t nlabels) {
  static const EmbeddingPlotStyle style = {
      "Diffusion Maps", "DiffusionMaps::plot_embedding dimension index out of range",
      "DiffusionMaps::plot_embedding: group_labels must have one entry per fitted observation", "Dim%zu", "", 1};
  return embedding_plot(p, embedding, dimension_x, dimension_y, labels, nlabels, &style, NULL);
}
