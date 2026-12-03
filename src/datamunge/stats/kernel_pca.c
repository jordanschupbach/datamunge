/** @file kernel_pca.c
 *  @brief Stable kernel centering, rank-aware spectral coordinates and query projection behind
 *         datamunge/stats/kernel_pca.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/kernel_pca.h>
#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "KernelPCA: out of memory"); }

/** @brief Converts extended arithmetic while rejecting overflow or invalid geometry. */
static datamunge_status finite_double(long double value, double* out) {
  const double result = (double)value;
  if (!isfinite(result))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: nonfinite or unrepresentable kernel geometry");
  if (out) *out = result;
  return DATAMUNGE_OK;
}

/** @brief Kernel parameters used by kernel_value(). */
typedef struct Kernel {
  datamunge_stats_KernelPCAKernel kind; /**< Family. */
  double gamma;                         /**< Scale. */
  double degree;                        /**< Polynomial degree. */
  double coef0;                         /**< Polynomial offset. */
} Kernel;

/** @brief Uncentred kernel value (RBF minus one) of two p-vectors, checked finite. */
static datamunge_status kernel_value(const Kernel* k, const double* a, const double* b, size_t p, long double* out) {
  long double dot = 0, distance = 0;
  for (size_t j = 0; j < p; ++j) {
    if (k->kind == DATAMUNGE_STATS_KERNEL_PCA_RBF) {
      const long double delta = (long double)a[j] - b[j];
      distance += delta * delta;
    } else
      dot += (long double)a[j] * b[j];
  }
  long double value;
  if (k->kind == DATAMUNGE_STATS_KERNEL_PCA_LINEAR)
    value = dot;
  else if (k->kind == DATAMUNGE_STATS_KERNEL_PCA_RBF)
    value = expm1l(-(long double)k->gamma * distance);
  else
    value = powl((long double)k->gamma * dot + k->coef0, (long double)k->degree);
  DATAMUNGE_TRY(finite_double(value, NULL));
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kernel_pca_kernel_value(const datamunge_stats_KernelPCAModel* m, const double* a,
                                                         const double* b, size_t p, long double* out) {
  const Kernel k = {m->kernel, m->gamma, m->degree, m->coef0};
  return kernel_value(&k, a, b, p, out);
}

void datamunge_stats_KernelPCAResult_free(datamunge_stats_KernelPCAResult* r) {
  if (!r) return;
  datamunge_free(r->kept_rows);
  datamunge_free(r->training);
  datamunge_free(r->feature_mean);
  datamunge_free(r->kernel_mean);
  datamunge_free(r->kernel_matrix);
  datamunge_free(r->centered);
  datamunge_free(r->all_eigenvalues);
  datamunge_free(r->eigenvalues);
  datamunge_free(r->dual);
  datamunge_free(r->embedding);
  memset(r, 0, sizeof *r);
}

/** @brief Whether @p t holds exactly the NUL-terminated @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
}

datamunge_status datamunge_stats_kernel_pca_check(size_t features, const datamunge_stats_KernelPCAOptions* o,
                                                  datamunge_stats_KernelPCAKernel* kernel) {
  if (features == 0 || o->n_components == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: nonempty features and positive n_components required");
  datamunge_stats_KernelPCAKernel kind;
  if (text_is(o->kernel, "linear"))
    kind = DATAMUNGE_STATS_KERNEL_PCA_LINEAR;
  else if (text_is(o->kernel, "rbf"))
    kind = DATAMUNGE_STATS_KERNEL_PCA_RBF;
  else if (text_is(o->kernel, "polynomial"))
    kind = DATAMUNGE_STATS_KERNEL_PCA_POLYNOMIAL;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: kernel must be linear, rbf or polynomial");
  if (kind != DATAMUNGE_STATS_KERNEL_PCA_LINEAR && (!isfinite(o->gamma) || o->gamma <= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: gamma must be finite and positive");
  if (kind == DATAMUNGE_STATS_KERNEL_PCA_POLYNOMIAL &&
      (!isfinite(o->degree) || o->degree < 1 || floor(o->degree) != o->degree || !isfinite(o->coef0) || o->coef0 < 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "KernelPCA: polynomial degree must be a positive integer and coef0 finite/nonnegative");
  *kernel = kind;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kernel_pca_fit(const double* const* values, const uint8_t* const* valid, size_t p,
                                                size_t nrows, const datamunge_stats_KernelPCAOptions* o,
                                                datamunge_stats_KernelPCAResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_stats_KernelPCAKernel kind;
  DATAMUNGE_TRY(datamunge_stats_kernel_pca_check(p, o, &kind));
  const Kernel kern = {kind, o->gamma, o->degree, o->coef0};
  const int linear = kind == DATAMUNGE_STATS_KERNEL_PCA_LINEAR;
  datamunge_status st = DATAMUNGE_OK;
  out->kernel = kind;
  out->features = p;
  out->kept_rows = datamunge_alloc((nrows ? nrows : 1) * sizeof(size_t));
  out->training = datamunge_alloc((nrows ? nrows : 1) * p * sizeof(double));
  if (!out->kept_rows || !out->training) {
    st = no_memory();
    goto fail;
  }
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int complete = 1;
    for (size_t j = 0; j < p && complete; ++j)
      if (valid && valid[j] && !valid[j][i]) complete = 0;
    if (!complete) continue;
    for (size_t j = 0; j < p; ++j) {
      const double value = values[j][i];
      if (!isfinite(value)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: retained predictors must be finite");
        goto fail;
      }
      out->training[n * p + j] = value;
    }
    out->kept_rows[n++] = i;
  }
  out->observations = n;
  const size_t k = o->n_components;
  if (n < 2 || k >= n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: n_components must be less than the complete row count");
    goto fail;
  }
  const double* T = out->training;
  long double* working = datamunge_alloc(n * n * sizeof *working);
  double* normalized = datamunge_alloc(n * n * sizeof *normalized);
  double* evecs = datamunge_alloc(n * n * sizeof *evecs);
  out->feature_mean = datamunge_calloc(p, sizeof(long double));
  out->kernel_mean = datamunge_calloc(n, sizeof(long double));
  out->kernel_matrix = datamunge_alloc(n * n * sizeof(double));
  out->centered = datamunge_alloc(n * n * sizeof(double));
  out->all_eigenvalues = datamunge_alloc(n * sizeof(double));
  out->eigenvalues = datamunge_alloc(k * sizeof(double));
  out->dual = datamunge_alloc(n * k * sizeof(double));
  out->embedding = datamunge_alloc(n * k * sizeof(double));
  if (!working || !normalized || !evecs || !out->feature_mean || !out->kernel_mean || !out->kernel_matrix ||
      !out->centered || !out->all_eigenvalues || !out->eigenvalues || !out->dual || !out->embedding) {
    st = no_memory();
    goto done;
  }
  long double* fm = out->feature_mean;
  long double* km = out->kernel_mean;
  double* K = out->kernel_matrix;
  double* C = out->centered;
  double* ev = out->all_eigenvalues;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) fm[j] += (long double)T[i * p + j] / n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) {
      long double value = 0;
      if ((st = kernel_value(&kern, T + i * p, T + j * p, p, &value)) != DATAMUNGE_OK) goto done;
      working[i * n + j] = working[j * n + i] = value;
      double kv = 0;
      if ((st = finite_double(value + (kind == DATAMUNGE_STATS_KERNEL_PCA_RBF ? 1.L : 0.L), &kv)) != DATAMUNGE_OK)
        goto done;
      K[i * n + j] = K[j * n + i] = kv;
    }
  long double grand = 0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) km[i] += working[i * n + j] / n;
    grand += km[i] / n;
  }
  out->kernel_grand_mean = grand;
  double scale = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) {
      long double value = working[i * n + j] - km[i] - km[j] + grand;
      if (linear) {
        value = 0;
        for (size_t c = 0; c < p; ++c) value += (T[i * p + c] - fm[c]) * (T[j * p + c] - fm[c]);
      }
      double cv = 0;
      if ((st = finite_double(value, &cv)) != DATAMUNGE_OK) goto done;
      C[i * n + j] = C[j * n + i] = cv;
      scale = scale < fabs(cv) ? fabs(cv) : scale;
    }
  if (!(scale > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: centred kernel has zero rank");
    goto done;
  }
  for (size_t i = 0; i < n * n; ++i) normalized[i] = C[i] / scale;
  st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(normalized, n, n), ev, datamunge_mat_f64_of(evecs, n, n));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < n; ++c)
    if ((st = finite_double((long double)ev[c] * scale, &ev[c])) != DATAMUNGE_OK) goto done;
  out->tolerance = 64 * DBL_EPSILON * (double)n * (0. < ev[0] ? ev[0] : 0.);
  if (ev[n - 1] < -out->tolerance) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: materially negative centred-kernel eigenvalue");
    goto done;
  }
  for (size_t c = 0; c < n; ++c)
    if (ev[c] > out->tolerance) ++out->rank;
  if (n - 1 < out->rank) out->rank = n - 1;
  if (k > out->rank) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelPCA: requested components exceed numerical kernel rank");
    goto done;
  }
  out->n_components = k;
  for (size_t c = 0; c < k; ++c) {
    const double lambda = ev[c], root = sqrt(lambda);
    out->eigenvalues[c] = lambda;
    size_t pivot = 0;
    for (size_t i = 1; i < n; ++i)
      if (fabs(evecs[i * n + c]) > fabs(evecs[pivot * n + c])) pivot = i;
    const double sign = evecs[pivot * n + c] < 0 ? -1 : 1;
    for (size_t i = 0; i < n; ++i) {
      out->embedding[i * k + c] = evecs[i * n + c] * sign * root;
      if ((st = finite_double((long double)evecs[i * n + c] * sign / root, &out->dual[i * k + c])) != DATAMUNGE_OK)
        goto done;
    }
  }
done:
  datamunge_free(working);
  datamunge_free(normalized);
  datamunge_free(evecs);
  if (st == DATAMUNGE_OK) return st;
fail:
  datamunge_stats_KernelPCAResult_free(out);
  return st;
}

datamunge_status datamunge_stats_kernel_pca_project(const datamunge_stats_KernelPCAModel* m,
                                                    const double* const* values, const uint8_t* const* valid,
                                                    size_t nrows, double* scores, double* norm_squared,
                                                    double* projected_squared,
                                                    datamunge_stats_KernelPCARowStatus* status) {
  const size_t n = m->observations, p = m->features, k = m->n_components;
  const Kernel kern = {m->kernel, m->gamma, m->degree, m->coef0};
  const int linear = m->kernel == DATAMUNGE_STATS_KERNEL_PCA_LINEAR;
  double* query = datamunge_alloc((p ? p : 1) * sizeof *query);
  long double* cross = datamunge_alloc((n ? n : 1) * sizeof *cross);
  datamunge_status st = DATAMUNGE_OK;
  if (!query || !cross) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < nrows; ++r) {
    for (size_t c = 0; c < k; ++c) scores[r * k + c] = NAN;
    norm_squared[r] = NAN;
    projected_squared[r] = NAN;
    status[r] = DATAMUNGE_STATS_KERNEL_PCA_OK;
    for (size_t j = 0; j < p && status[r] == DATAMUNGE_STATS_KERNEL_PCA_OK; ++j) {
      if (valid && valid[j] && !valid[j][r])
        status[r] = DATAMUNGE_STATS_KERNEL_PCA_MISSING_PREDICTOR;
      else if (!isfinite(values[j][r]))
        status[r] = DATAMUNGE_STATS_KERNEL_PCA_NONFINITE_PREDICTOR;
      else
        query[j] = values[j][r];
    }
    if (status[r] != DATAMUNGE_STATS_KERNEL_PCA_OK) continue;
    long double mean = 0;
    for (size_t i = 0; i < n; ++i) {
      if ((st = kernel_value(&kern, query, m->training + i * p, p, &cross[i])) != DATAMUNGE_OK) goto done;
      mean += cross[i] / n;
    }
    long double self = 0;
    if ((st = kernel_value(&kern, query, query, p, &self)) != DATAMUNGE_OK) goto done;
    self = self - 2 * mean + m->kernel_grand_mean;
    for (size_t i = 0; i < n; ++i) {
      cross[i] = cross[i] - mean - m->kernel_mean[i] + m->kernel_grand_mean;
      if (linear) {
        cross[i] = 0;
        for (size_t j = 0; j < p; ++j)
          cross[i] += (query[j] - m->feature_mean[j]) * (m->training[i * p + j] - m->feature_mean[j]);
      }
    }
    if (linear) {
      self = 0;
      for (size_t j = 0; j < p; ++j) {
        const long double delta = query[j] - m->feature_mean[j];
        self += delta * delta;
      }
    }
    long double projected = 0;
    for (size_t c = 0; c < k; ++c) {
      long double score = 0;
      for (size_t i = 0; i < n; ++i) score += cross[i] * m->dual[i * k + c];
      if ((st = finite_double(score, &scores[r * k + c])) != DATAMUNGE_OK) goto done;
      projected += score * score;
    }
    if ((st = finite_double(0.L < self ? self : 0.L, &norm_squared[r])) != DATAMUNGE_OK) goto done;
    if ((st = finite_double(projected, &projected_squared[r])) != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(query);
  datamunge_free(cross);
  return st;
}

void datamunge_stats_kernel_pca_spectrum(const double* ev, size_t n, size_t rank, double* variance, double* share,
                                         double* cumulative, double* residual) {
  long double total = 0, used = 0;
  for (size_t c = 0; c < rank; ++c) total += ev[c];
  for (size_t c = 0; c < n; ++c) {
    const double positive = c < rank ? ev[c] : 0;
    used += positive;
    variance[c] = ev[c] / (double)(n - 1);
    share[c] = (double)(positive / total);
    cumulative[c] = (double)(used / total);
    const long double rest = total - used;
    residual[c] = (double)(0.L < rest ? rest : 0.L);
  }
}

datamunge_status datamunge_stats_kernel_pca_diagnostics(const double* all_eigenvalues, size_t rank,
                                                        const double* eigenvalues, const double* centered,
                                                        const double* dual, const double* embedding, size_t n, size_t k,
                                                        double out[5]) {
  long double total = 0, used = 0, row_max = 0, error = 0, norm = 0;
  for (size_t c = 0; c < rank; ++c) total += all_eigenvalues[c];
  for (size_t c = 0; c < k; ++c) used += eigenvalues[c];
  for (size_t i = 0; i < n; ++i) {
    long double mean = 0;
    for (size_t j = 0; j < n; ++j) mean += (long double)centered[i * n + j] / n;
    row_max = row_max < fabsl(mean) ? fabsl(mean) : row_max;
    for (size_t c = 0; c < k; ++c) {
      long double value = 0;
      for (size_t j = 0; j < n; ++j) value += (long double)centered[i * n + j] * dual[j * k + c];
      const long double target = embedding[i * k + c], delta = value - target;
      error += delta * delta;
      norm += target * target;
    }
  }
  DATAMUNGE_TRY(finite_double(total, &out[0]));
  out[1] = (double)(used / total);
  const long double rest = total - used;
  out[2] = (double)((0.L < rest ? rest : 0.L) / n);
  out[3] = (double)row_max;
  out[4] = (double)sqrtl(error / norm);
  return DATAMUNGE_OK;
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

datamunge_status datamunge_stats_kernel_pca_plot(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 embedding,
                                                 size_t component_x, size_t component_y,
                                                 const datamunge_text* labels, size_t nlabels) {
  static const EmbeddingPlotStyle style = {
      "Kernel Principal Component Analysis", "KernelPCA::plot_embedding: component unavailable",
      "KernelPCA::plot_embedding: one external label per retained row required", "KPC%zu", "observations", 0};
  return embedding_plot(p, embedding, component_x, component_y, labels, nlabels, &style, NULL);
}
