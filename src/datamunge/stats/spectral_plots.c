/** @file spectral_plots.c
 *  @brief Laplacian spectrum, eigengap, affinity heatmap and spectral embedding plots.
 */
#include <datamunge/stats/spectral_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdlib.h>

/** @brief Colour of the eigenvalue series. */
static const datamunge_plot_RGB blue = {37, 99, 235, 1};
/** @brief Colour of eigengap markers and heatmap cluster boundaries. */
static const datamunge_plot_RGB orange = {234, 88, 12, 1};

/** @brief Reports an allocation failure in a named diagnostic. */
static datamunge_status no_memory(const char* caller) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", caller);
}

/** @brief Checks symmetric weights and sums each row's off-diagonal entries in input order. */
static datamunge_status degrees(datamunge_cmat_f64 affinity, double* degree) {
  const size_t n = affinity.rows;
  for (size_t i = 0; i < n; ++i) {
    double sum = 0;
    for (size_t j = 0; j < n; ++j) {
      const double w = datamunge_cmat_f64_get(affinity, i, j);
      if (w < 0 || !isfinite(w))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "normalized_laplacian_spectrum: weights must be finite and nonnegative");
      if (fabs(w - datamunge_cmat_f64_get(affinity, j, i)) > 1e-12 * (1 + fabs(w)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized_laplacian_spectrum: affinity must be symmetric");
      if (i != j) sum += w;
    }
    degree[i] = sum;
  }
  return DATAMUNGE_OK;
}

/** @brief Orders finite or infinite nonnegative eigenvalues. */
static int compare_eigenvalues(const void* left, const void* right) {
  const double a = *(const double*)left, b = *(const double*)right;
  return (a > b) - (a < b);
}

datamunge_status datamunge_stats_normalized_laplacian_spectrum(datamunge_cmat_f64 affinity, datamunge_vec_f64 out) {
  const size_t n = affinity.rows;
  if (!n || affinity.cols != n || !affinity.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized_laplacian_spectrum: affinity must be nonempty and square");
  if (!out.data || out.size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized_laplacian_spectrum: need one output per vertex");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(double)) / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "normalized_laplacian_spectrum: Laplacian exceeds storage capacity");
  double* degree = datamunge_alloc(n * sizeof(*degree));
  if (!degree) return no_memory("normalized_laplacian_spectrum");
  double* laplacian = NULL;
  double* vectors = NULL;
  datamunge_status status = degrees(affinity, degree);
  if (status != DATAMUNGE_OK) goto done;
  laplacian = datamunge_alloc(n * n * sizeof(*laplacian));
  vectors = datamunge_alloc(n * n * sizeof(*vectors));
  if (!laplacian || !vectors) {
    status = no_memory("normalized_laplacian_spectrum");
    goto done;
  }
  /* The eigensolver reflects the upper triangle when it makes its working
     copy. Use the same weights for both triangles when symmetry is approximate. */
  for (size_t i = 0; i < n; ++i) {
    laplacian[i * n + i] = degree[i] > 0 ? 1.0 : 0.0;
    for (size_t j = i + 1; j < n; ++j) {
      double value = 0;
      if (degree[i] > 0 && degree[j] > 0)
        value = -datamunge_cmat_f64_get(affinity, i, j) / sqrt(degree[i] * degree[j]);
      laplacian[i * n + j] = value;
      laplacian[j * n + i] = value;
    }
  }
  /* The degrees are no longer needed, so their buffer receives the eigenvalues. */
  status = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(laplacian, n, n), degree,
                                               datamunge_mat_f64_of(vectors, n, n));
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i)
    if (!(degree[i] > 0)) degree[i] = 0;
  qsort(degree, n, sizeof(*degree), compare_eigenvalues);
  for (size_t i = 0; i < n; ++i) *datamunge_vec_f64_at(out, i) = degree[i];
done:
  datamunge_free(vectors);
  datamunge_free(laplacian);
  datamunge_free(degree);
  return status;
}

/** @brief Clamps the candidate count given at least two eigenvalues. */
static size_t gap_limit(size_t max_k, size_t size) {
  if (!max_k) return 1;
  return max_k < size ? max_k : size - 1;
}

datamunge_status datamunge_stats_eigengap_index(datamunge_cvec_f64 eigenvalues, size_t max_k, size_t* out) {
  if (eigenvalues.size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigengap_index: need at least two eigenvalues");
  if (!eigenvalues.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigengap_index: missing input or output buffer");
  const size_t limit = gap_limit(max_k, eigenvalues.size);
  size_t best = 1;
  double best_gap = datamunge_cvec_f64_get(eigenvalues, 1) - datamunge_cvec_f64_get(eigenvalues, 0);
  for (size_t k = 2; k <= limit; ++k) {
    const double gap = datamunge_cvec_f64_get(eigenvalues, k) - datamunge_cvec_f64_get(eigenvalues, k - 1);
    if (gap > best_gap) {
      best = k;
      best_gap = gap;
    }
  }
  *out = best;
  return DATAMUNGE_OK;
}

/** @brief Writes the title, subtitle, and both axis labels. */
static datamunge_status set_text(datamunge_plot_PlotBuilder* plot, const char* title, const char* subtitle,
    const char* x_label, const char* y_label) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x_label)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y_label));
}

datamunge_status datamunge_stats_plot_eigengap(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 eigenvalues,
    size_t max_k) {
  size_t k;
  DATAMUNGE_TRY(datamunge_stats_eigengap_index(eigenvalues, max_k, &k));
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_eigengap: missing plot builder");
  const size_t shown = gap_limit(max_k, eigenvalues.size) + 1;
  double* coordinates = datamunge_calloc(shown, 2 * sizeof(double));
  datamunge_text* ticks = datamunge_calloc(shown, sizeof(*ticks));
  char (*tick_text)[32] = datamunge_calloc(shown, sizeof(*tick_text));
  datamunge_status status;
  if (!coordinates || !ticks || !tick_text) {
    status = no_memory("plot_eigengap");
    goto done;
  }
  double* val = coordinates + shown;
  for (size_t i = 0; i < shown; ++i) {
    coordinates[i] = (double)(i + 1);
    val[i] = datamunge_cvec_f64_get(eigenvalues, i);
    datamunge_plot_format_value(coordinates[i], 4, tick_text[i], sizeof(tick_text[i]));
    ticks[i] = datamunge_text_of(tick_text[i]);
  }
  status = datamunge_plot_line(plot, coordinates, shown, val, shown, datamunge_text_of(""), blue, 1.6);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_points(plot, coordinates, shown, val, shown, datamunge_text_of("eigenvalue"), blue, 6);
  if (status != DATAMUNGE_OK) goto done;
  const double mid = (double)k + .5, marker_x[] = {mid, mid}, marker_y[] = {val[k - 1], val[k]};
  status = datamunge_plot_line(plot, marker_x, 2, marker_y, 2, datamunge_text_of("largest gap"), orange, 3);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_x_ticks(plot, coordinates, shown, ticks, shown);
  if (status != DATAMUNGE_OK) goto done;
  const double last = val[shown - 1];
  status = datamunge_plot_PlotSettings_set_y_limits(plot->vt->settings(plot->self), 0,
                                                    1.3 * (last < 1e-12 ? 1e-12 : last));
  if (status != DATAMUNGE_OK) goto done;
  char left[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], right[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[2 * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 96];
  datamunge_plot_format_value(val[k - 1], 3, left, sizeof(left));
  datamunge_plot_format_value(val[k], 3, right, sizeof(right));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "gap after λ%zu (%s → %s): suggests %zu cluster%s", k, left, right, k,
                          k == 1 ? "" : "s");
  status = set_text(plot, "Eigenvalue gap", subtitle, "index", "normalized Laplacian eigenvalue");
done:
  datamunge_free(tick_text);
  datamunge_free(ticks);
  datamunge_free(coordinates);
  return status;
}

/** @brief One vertex's key for stable ordering by cluster. */
typedef struct AffinityVertex {
  size_t label; /**< Cluster label. */
  size_t index; /**< Position in the original affinity matrix. */
} AffinityVertex;

/** @brief Sorts by cluster label and then by original row order. */
static int compare_vertices(const void* left, const void* right) {
  const AffinityVertex* a = left;
  const AffinityVertex* b = right;
  if (a->label != b->label) return (a->label > b->label) - (a->label < b->label);
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Adds both separator lines at each change of cluster. */
static datamunge_status block_boundaries(datamunge_plot_PlotBuilder* plot, const AffinityVertex* order, size_t n) {
  const double span[] = {-.5, (double)n - .5};
  for (size_t i = 1; i < n; ++i)
    if (order[i - 1].label != order[i].label) {
      const double cut = (double)i - .5, row = (double)n - 1 - cut;
      const double x[] = {cut, cut}, y[] = {row, row};
      DATAMUNGE_TRY(datamunge_plot_line(plot, x, 2, span, 2, datamunge_text_of(""), orange, 2.6));
      DATAMUNGE_TRY(datamunge_plot_line(plot, span, 2, y, 2, datamunge_text_of(""), orange, 2.6));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_affinity_matrix(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 affinity,
    datamunge_cvec_sz labels, const datamunge_text* names, size_t name_count) {
  const size_t n = affinity.rows;
  if (affinity.cols != n || labels.size != n || (n && (!affinity.data || !labels.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_affinity_matrix: square affinity and one label per vertex required");
  if (name_count && (name_count != n || !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_affinity_matrix: one name per vertex");
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_affinity_matrix: missing plot builder");
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_heatmap: matrix is empty");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(double)) / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_affinity_matrix: affinity exceeds storage capacity");
  AffinityVertex* order = datamunge_alloc(n * sizeof(*order));
  double* values = datamunge_alloc(n * n * sizeof(*values));
  datamunge_cvec_f64* rows = datamunge_alloc(n * sizeof(*rows));
  datamunge_status status;
  if (!order || !values || !rows) {
    status = no_memory("plot_affinity_matrix");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) order[i] = (AffinityVertex){datamunge_cvec_sz_get(labels, i), i};
  qsort(order, n, sizeof(*order), compare_vertices);
  double within = 0, between = 0;
  size_t nw = 0, nb = 0;
  for (size_t a = 0; a < n; ++a) {
    double* row = values + a * n;
    rows[a] = datamunge_cvec_f64_of(row, n);
    for (size_t b = 0; b < n; ++b) {
      row[b] = datamunge_cmat_f64_get(affinity, order[a].index, order[b].index);
      if (a == b) continue;
      if (order[a].label == order[b].label) {
        within += row[b];
        ++nw;
      } else {
        between += row[b];
        ++nb;
      }
    }
  }
  datamunge_plot_HeatmapOptions options = datamunge_plot_HeatmapOptions_default();
  options.color_bar_label = datamunge_text_of("affinity");
  options.cell_border = (datamunge_plot_RGB){255, 255, 255, n > 40 ? 0.0 : 1.0};
  datamunge_text sorted_names[40];
  if (name_count && n <= 40) {
    for (size_t i = 0; i < n; ++i) sorted_names[i] = names[order[i].index];
    options.row_labels = options.col_labels = sorted_names;
    options.n_row_labels = options.n_col_labels = n;
  }
  status = datamunge_plot_heatmap(plot, rows, n, &options);
  if (status != DATAMUNGE_OK) goto done;
  status = block_boundaries(plot, order, n);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Affinity matrix, grouped by cluster"));
  if (status != DATAMUNGE_OK) goto done;
  char left[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], right[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[2 * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 60];
  datamunge_plot_format_value(nw ? within / (double)nw : 0.0, 3, left, sizeof(left));
  datamunge_plot_format_value(nb ? between / (double)nb : 0.0, 3, right, sizeof(right));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "mean affinity within clusters %s, between clusters %s", left, right);
  status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
done:
  datamunge_free(rows);
  datamunge_free(values);
  datamunge_free(order);
  return status;
}

/** @brief Draws the unit circle sampled at the original 97 angles. */
static datamunge_status unit_circle(datamunge_plot_PlotBuilder* plot) {
  const double pi = 0x1.921fb54442d18p+1;
  double x[97], y[97];
  for (size_t i = 0; i < 97; ++i) {
    const double angle = 2 * pi * (double)i / 96;
    x[i] = cos(angle);
    y[i] = sin(angle);
  }
  return datamunge_plot_line(plot, x, 97, y, 97, datamunge_text_of(""), (datamunge_plot_RGB){203, 213, 225, 1}, 1);
}

/** @brief Draws one scatter layer per label, keeping point order within each layer. */
static datamunge_status embedding_clusters(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    datamunge_cvec_sz labels, size_t cx, size_t cy, size_t clusters) {
  const size_t n = embedding.rows;
  double* x = datamunge_calloc(n, 2 * sizeof(double));
  if (!x) return no_memory("plot_spectral_embedding");
  double* y = x + n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t k = 0; k < clusters; ++k) {
    size_t used = 0;
    for (size_t i = 0; i < n; ++i)
      if (datamunge_cvec_sz_get(labels, i) == k) {
        x[used] = datamunge_cmat_f64_get(embedding, i, cx);
        y[used] = datamunge_cmat_f64_get(embedding, i, cy);
        ++used;
      }
    char label[40];
    datamunge_text_snprintf(label, sizeof(label), "cluster %zu", k + 1);
    status = datamunge_plot_points(plot, x, used, y, used, datamunge_text_of(label), datamunge_plot_class_color(k), 6);
    if (status != DATAMUNGE_OK) break;
  }
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_stats_plot_spectral_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    datamunge_cvec_sz labels, size_t column_x, size_t column_y, const datamunge_text* names, size_t name_count) {
  const size_t n = embedding.rows;
  if (column_x >= embedding.cols || column_y >= embedding.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spectral_embedding: embedding column out of range");
  if (name_count && (name_count != n || !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spectral_embedding: one name per point");
  if (labels.size < n || (labels.size && !labels.data) || (n && !embedding.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spectral_embedding: one label per point required");
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_spectral_embedding: missing plot builder");
  size_t clusters = 0;
  for (size_t i = 0; i < labels.size; ++i) {
    const size_t count = datamunge_cvec_sz_get(labels, i) + 1;
    if (clusters < count) clusters = count;
  }
  DATAMUNGE_TRY(unit_circle(plot));
  DATAMUNGE_TRY(embedding_clusters(plot, embedding, labels, column_x, column_y, clusters));
  if (name_count && n <= 40)
    for (size_t i = 0; i < n; ++i)
      DATAMUNGE_TRY(datamunge_plot_text(plot, datamunge_cmat_f64_get(embedding, i, column_x) * 1.12,
          datamunge_cmat_f64_get(embedding, i, column_y) * 1.12, names[i], (datamunge_plot_RGB){51, 65, 85, 1}, 12, .5));
  datamunge_plot_PlotSettings* settings = plot->vt->settings(plot->self);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(settings, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -1.25, 1.25));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -1.25, 1.25));
  char subtitle[120], x_label[40], y_label[40];
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%zu cluster%s; columns %zu and %zu of the embedding", clusters,
                          clusters == 1 ? "" : "s", column_x + 1, column_y + 1);
  datamunge_text_snprintf(x_label, sizeof(x_label), "eigenvector %zu", column_x + 1);
  datamunge_text_snprintf(y_label, sizeof(y_label), "eigenvector %zu", column_y + 1);
  return set_text(plot, "Spectral embedding", subtitle, x_label, y_label);
}
