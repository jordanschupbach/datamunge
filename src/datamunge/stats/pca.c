/** @file pca.c
 *  @brief Checked preprocessing, normalized Gram PCA and direct projection-error diagnostics
 *         behind datamunge/stats/pca.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/pca.h>
#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "PCA: out of memory"); }

/** @brief Converts an intermediate to finite double, permitting underflow to zero. */
static datamunge_status finite_value(long double value, double* out) {
  const double result = (double)value;
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: nonfinite or unrepresentable arithmetic");
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Entry (i, j) of a view. */
static double get(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief Writable entry (i, j) of a view. */
static double* ref(datamunge_mat_f64 m, size_t i, size_t j) {
  return &m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

void datamunge_stats_PCAResult_free(datamunge_stats_PCAResult* r) {
  if (!r) return;
  datamunge_free(r->kept_rows);
  datamunge_free(r->means);
  datamunge_free(r->scales);
  datamunge_free(r->covariance);
  datamunge_free(r->loadings);
  datamunge_free(r->explained_variance);
  datamunge_free(r->scores);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_pca_project(datamunge_cmat_f64 z, datamunge_cmat_f64 loadings, datamunge_mat_f64 out) {
  if (z.cols != loadings.rows || out.rows != z.rows || out.cols != loadings.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: projection shapes do not match");
  for (size_t i = 0; i < z.rows; ++i)
    for (size_t c = 0; c < loadings.cols; ++c) {
      long double sum = 0;
      for (size_t j = 0; j < z.cols; ++j) sum += (long double)get(z, i, j) * get(loadings, j, c);
      DATAMUNGE_TRY(finite_value(sum, ref(out, i, c)));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pca_fit(const double* const* values, const uint8_t* const* valid, size_t p,
                                         size_t nrows, const datamunge_stats_PCAOptions* o,
                                         datamunge_stats_PCAResult* out) {
  memset(out, 0, sizeof *out);
  if (p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: nonempty features required");
  datamunge_status st = DATAMUNGE_OK;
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
  out->features = p;
  if (n < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: fewer than two complete rows");
    goto fail;
  }
  double* x = datamunge_alloc(n * p * sizeof *x);
  double* normalized = datamunge_alloc(p * p * sizeof *normalized);
  out->means = datamunge_calloc(p, sizeof(double));
  out->scales = datamunge_alloc(p * sizeof(double));
  out->covariance = datamunge_calloc(p * p, sizeof(double));
  out->loadings = datamunge_alloc(p * p * sizeof(double));
  out->explained_variance = datamunge_alloc(p * sizeof(double));
  out->scores = datamunge_alloc(n * p * sizeof(double));
  if (!x || !normalized || !out->means || !out->scales || !out->covariance || !out->loadings ||
      !out->explained_variance || !out->scores) {
    st = no_memory();
    goto done;
  }
  double* mean = out->means;
  double* scale = out->scales;
  double* cov = out->covariance;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if ((st = finite_value(values[j][kept[i]], &x[i * p + j])) != DATAMUNGE_OK) goto done;
  for (size_t j = 0; j < p; ++j) scale[j] = 1;
  for (size_t j = 0; j < p; ++j) {
    if (o->center) {
      long double sum = 0;
      for (size_t i = 0; i < n; ++i) sum += x[i * p + j];
      if ((st = finite_value(sum / n, &mean[j])) != DATAMUNGE_OK) goto done;
    }
    long double square = 0;
    for (size_t i = 0; i < n; ++i) {
      if ((st = finite_value((long double)x[i * p + j] - mean[j], &x[i * p + j])) != DATAMUNGE_OK) goto done;
      square += (long double)x[i * p + j] * x[i * p + j];
    }
    if (o->scale) {
      double sd = 0;
      if ((st = finite_value(sqrtl(square / (n - 1)), &sd)) != DATAMUNGE_OK) goto done;
      scale[j] = sd > 0 ? sd : 1;
      for (size_t i = 0; i < n; ++i)
        if ((st = finite_value((long double)x[i * p + j] / scale[j], &x[i * p + j])) != DATAMUNGE_OK) goto done;
    }
  }
  double norm = 0;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = j; k < p; ++k) {
      long double sum = 0;
      for (size_t i = 0; i < n; ++i) sum += (long double)x[i * p + j] * x[i * p + k];
      double value = 0;
      if ((st = finite_value(sum / (n - 1), &value)) != DATAMUNGE_OK) goto done;
      cov[j * p + k] = cov[k * p + j] = value;
      norm = norm < fabs(value) ? fabs(value) : norm;
    }
  memcpy(normalized, cov, p * p * sizeof *normalized);
  if (norm > 0)
    for (size_t j = 0; j < p * p; ++j) normalized[j] /= norm;
  st = datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(normalized, p, p), 1e-12, 100, out->explained_variance,
                                         datamunge_mat_f64_of(out->loadings, p, p));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < p; ++c) {
    double value = 0;
    if ((st = finite_value((long double)out->explained_variance[c] * norm, &value)) != DATAMUNGE_OK) goto done;
    out->explained_variance[c] = 0. < value ? value : 0.;
  }
  {
    const size_t big = n < p ? p : n;
    const long double threshold = 64.L * big * DBL_EPSILON * out->explained_variance[0];
    for (size_t c = 0; c < p; ++c)
      if (out->explained_variance[c] > threshold) ++out->rank;
  }
  st = datamunge_stats_pca_project(datamunge_cmat_f64_of(x, n, p), datamunge_cmat_f64_of(out->loadings, p, p),
                                   datamunge_mat_f64_of(out->scores, n, p));
done:
  datamunge_free(x);
  datamunge_free(normalized);
  if (st == DATAMUNGE_OK) return st;
fail:
  datamunge_stats_PCAResult_free(out);
  return st;
}

datamunge_status datamunge_stats_pca_preprocess(const double* const* values, const uint8_t* const* valid, size_t p,
                                                size_t m, const double* mean, const double* scale, double* z) {
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < p; ++j) {
      if (valid && valid[j] && !valid[j][i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: null query feature");
      double value = 0;
      DATAMUNGE_TRY(finite_value(values[j][i], &value));
      DATAMUNGE_TRY(finite_value(((long double)value - mean[j]) / scale[j], &z[i * p + j]));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pca_reconstruct(datamunge_cmat_f64 t, datamunge_cmat_f64 loadings, const double* mean,
                                                 const double* scale, size_t components, datamunge_mat_f64 out) {
  if (components > loadings.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: invalid component prefix");
  for (size_t i = 0; i < t.rows; ++i)
    for (size_t j = 0; j < loadings.cols; ++j) {
      long double value = 0;
      for (size_t c = 0; c < components; ++c) value += (long double)get(t, i, c) * get(loadings, j, c);
      DATAMUNGE_TRY(finite_value(mean[j] + value * scale[j], ref(out, i, j)));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pca_reconstruction_curve(datamunge_cmat_f64 z, datamunge_cmat_f64 loadings,
                                                          const double* scale, double* sse, double* rmse,
                                                          double* original) {
  const size_t m = z.rows, p = z.cols, nc = loadings.cols;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCA: reconstruction curve requires query rows");
  double* t = datamunge_alloc(m * nc * sizeof *t);
  long double* approximate = datamunge_calloc(m * p, sizeof *approximate);
  datamunge_status st = DATAMUNGE_OK;
  if (!t || !approximate) {
    st = no_memory();
    goto done;
  }
  st = datamunge_stats_pca_project(z, loadings, datamunge_mat_f64_of(t, m, nc));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k <= nc; ++k) {
    long double error = 0, raw_error = 0;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < p; ++j) {
        if (k) approximate[i * p + j] += (long double)t[i * nc + k - 1] * get(loadings, j, k - 1);
        const long double d = (long double)get(z, i, j) - approximate[i * p + j];
        error += d * d;
        raw_error += d * d * scale[j] * scale[j];
      }
    const long double entries = (long double)m * p;
    if ((st = finite_value(error, &sse[k])) != DATAMUNGE_OK) goto done;
    if ((st = finite_value(sqrtl(error / entries), &rmse[k])) != DATAMUNGE_OK) goto done;
    if ((st = finite_value(sqrtl(raw_error / entries), &original[k])) != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(t);
  datamunge_free(approximate);
  return st;
}

void datamunge_stats_pca_variance_ratio(const double* variance, size_t p, double* out) {
  long double total = 0;
  for (size_t i = 0; i < p; ++i) total += variance[i];
  for (size_t i = 0; i < p; ++i) out[i] = 0.0;
  if (total <= 0.0) return;
  for (size_t i = 0; i < p; ++i) out[i] = (double)(variance[i] / total);
}

void datamunge_stats_pca_cumulative_variance_ratio(const double* variance, size_t p, double* out) {
  datamunge_stats_pca_variance_ratio(variance, p, out);
  double running = 0.0;
  for (size_t i = 0; i < p; ++i) {
    running += out[i];
    out[i] = running;
  }
}

datamunge_status datamunge_stats_pca_tail_sse(const double* variance, size_t p, size_t observations, double* out) {
  long double remaining = 0;
  for (size_t c = p; c-- > 0;) {
    DATAMUNGE_TRY(finite_value(remaining * (observations - 1), &out[c]));
    remaining += variance[c];
  }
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

datamunge_status datamunge_stats_pca_plot_scores(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 scores,
                                                 const double* variance, size_t cx, size_t cy,
                                                 const datamunge_text* labels, size_t nlabels) {
  static const EmbeddingPlotStyle style = {
      "Principal Component Analysis", "PCA::plot_scores component index out of range",
      "PCA::plot_scores: group_labels must have one entry per fitted observation", "PC%zu (%.1f%%)", "", 0};
  const size_t k = scores.cols;
  double* ratio = datamunge_alloc((k ? k : 1) * sizeof *ratio);
  if (!ratio) return no_memory();
  datamunge_stats_pca_variance_ratio(variance, k, ratio);
  const datamunge_status st = embedding_plot(p, scores, cx, cy, labels, nlabels, &style, ratio);
  datamunge_free(ratio);
  return st;
}

datamunge_status datamunge_stats_pca_plot_scree(datamunge_plot_PlotBuilder* p, const double* variance, size_t n) {
  double* ratio = datamunge_alloc((n ? n : 1) * sizeof *ratio);
  char* names = datamunge_alloc((n ? n : 1) * 32);
  datamunge_text* views = datamunge_alloc((n ? n : 1) * sizeof *views);
  datamunge_status st = DATAMUNGE_OK;
  if (!ratio || !names || !views) {
    st = no_memory();
    goto done;
  }
  datamunge_stats_pca_variance_ratio(variance, n, ratio);
  for (size_t c = 0; c < n; ++c) {
    ratio[c] = ratio[c] * 100.0;
    datamunge_text_snprintf(names + 32 * c, 32, "PC%zu", c + 1);
    views[c] = datamunge_text_of(names + 32 * c);
  }
  st = datamunge_plot_barplot(p, ratio, n, views, n, datamunge_text_n(NULL, 0), datamunge_plot_class_color(0));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Scree Plot"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Component"));
  if (st == DATAMUNGE_OK)
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("% Variance Explained"));
done:
  datamunge_free(ratio);
  datamunge_free(names);
  datamunge_free(views);
  return st;
}
