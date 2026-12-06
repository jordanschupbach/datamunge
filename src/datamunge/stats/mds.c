/** @file mds.c
 *  @brief Classical scaling, spectral diagnostics, distance residuals and embedding plots.
 */
#include <datamunge/stats/mds.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>

#include "detail/embedding_scatter.h"

#include <math.h>
#include <string.h>

/** @brief Reports a failed allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "MDS: out of memory");
}

/** @brief Checks double matrix storage against the addressable object size. */
static int oversized(size_t rows, size_t cols) {
  return rows && cols > ((size_t)PTRDIFF_MAX / sizeof(double)) / rows;
}

void datamunge_stats_MDSFit_clear(datamunge_stats_MDSFit* fit) {
  if (!fit) return;
  datamunge_free(fit->kept_rows);
  datamunge_free(fit->eigenvalues);
  datamunge_free(fit->embedding);
  datamunge_free(fit->dissimilarities);
  datamunge_free(fit->gram);
  *fit = (datamunge_stats_MDSFit){0};
}

datamunge_status datamunge_stats_mds_check(size_t features, const datamunge_stats_MDSOptions* options) {
  if (!options)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: missing options");
  if (options->metric != DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN &&
      options->metric != DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: metric must be Euclidean or Manhattan");
  if (!features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: feature_columns must not be empty");
  if (!options->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: n_components must be at least 1");
  return DATAMUNGE_OK;
}

/** @brief Checks all distances and finds their maximum for the tolerance calculation. */
static datamunge_status distance_scale(datamunge_cmat_f64 distances, double* largest) {
  *largest = 0;
  for (size_t i = 0; i < distances.rows; ++i)
    for (size_t j = 0; j < distances.cols; ++j) {
      const double value = datamunge_cmat_f64_get(distances, i, j);
      if (!isfinite(value) || value < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: dissimilarities must be finite and non-negative");
      if (*largest < value) *largest = value;
    }
  return DATAMUNGE_OK;
}

/** @brief Symmetrizes accepted distances and fills their squared working copy. */
static datamunge_status square_distances(datamunge_cmat_f64 distances, double tolerance, double* accepted,
    double* squares) {
  const size_t n = distances.rows;
  for (size_t i = 0; i < n; ++i) {
    if (datamunge_cmat_f64_get(distances, i, i) > tolerance)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: dissimilarity diagonal must be zero");
    accepted[i * n + i] = 0;
    squares[i * n + i] = 0;
    for (size_t j = i + 1; j < n; ++j) {
      const double a = datamunge_cmat_f64_get(distances, i, j);
      const double b = datamunge_cmat_f64_get(distances, j, i);
      if (fabs(a - b) > tolerance)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: dissimilarities must be symmetric");
      const double d = 0.5 * a + 0.5 * b;
      const double square = d * d;
      if (!isfinite(square))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: squared dissimilarities exceed finite range");
      accepted[i * n + j] = accepted[j * n + i] = d;
      squares[i * n + j] = squares[j * n + i] = square;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Forms the Gram matrix with extended-precision row and grand means. */
static datamunge_status center_distances(const double* squares, size_t n, long double* means, double* gram) {
  long double grand = 0;
  for (size_t i = 0; i < n; ++i) {
    long double mean = 0;
    for (size_t j = 0; j < n; ++j) mean += squares[i * n + j];
    means[i] = mean / n;
    grand += means[i] / n;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) {
      const long double square = squares[i * n + j];
      const double value = (double)(-0.5L * (square - means[i] - means[j] + grand));
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: centred Gram entries exceed finite range");
      gram[i * n + j] = gram[j * n + i] = value;
    }
  return DATAMUNGE_OK;
}

/** @brief Scales leading eigenvectors and computes the retained positive inertia. */
static void coordinates(datamunge_stats_MDSFit* fit, const double* vectors) {
  const size_t n = fit->observations, k = fit->n_components;
  double positive = 0, used = 0;
  for (size_t i = 0; i < n; ++i)
    if (fit->eigenvalues[i] > 0) positive += fit->eigenvalues[i];
  for (size_t c = 0; c < k; ++c) {
    const double eigenvalue = fit->eigenvalues[c];
    const double value = eigenvalue < 0 ? 0 : eigenvalue;
    used += value;
    const double scale = sqrt(value);
    for (size_t i = 0; i < n; ++i) fit->embedding[i * k + c] = vectors[i * n + c] * scale;
  }
  fit->goodness_of_fit = positive > 0 ? used / positive : 0;
}

datamunge_status datamunge_stats_mds_from_distances(datamunge_cmat_f64 dissimilarities, size_t n_components,
    datamunge_stats_MDSFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: missing result");
  *out = (datamunge_stats_MDSFit){0};
  const size_t n = dissimilarities.rows, k = n_components;
  if (n < 2 || dissimilarities.cols != n || !dissimilarities.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: dissimilarities must be square with at least two rows");
  if (!k || k >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: n_components must be in [1, observations-1]");
  if (oversized(n, n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MDS: dense workspace exceeds storage capacity");
  double largest;
  DATAMUNGE_TRY(distance_scale(dissimilarities, &largest));
  datamunge_stats_MDSFit fit = {.observations = n, .n_components = k};
  fit.dissimilarities = datamunge_alloc(n * n * sizeof(double));
  fit.gram = datamunge_alloc(n * n * sizeof(double));
  fit.eigenvalues = datamunge_alloc(n * sizeof(double));
  fit.embedding = datamunge_alloc(n * k * sizeof(double));
  fit.kept_rows = datamunge_alloc(n * sizeof(size_t));
  double* square = datamunge_alloc(n * n * sizeof(double));
  long double* means = datamunge_alloc(n * sizeof(long double));
  datamunge_status status = DATAMUNGE_OK;
  if (!fit.dissimilarities || !fit.gram || !fit.eigenvalues || !fit.embedding || !fit.kept_rows || !square || !means) {
    status = no_memory();
    goto done;
  }
  status = square_distances(dissimilarities, 1e-12 * largest, fit.dissimilarities, square);
  if (status != DATAMUNGE_OK) goto done;
  status = center_distances(square, n, means, fit.gram);
  if (status != DATAMUNGE_OK) goto done;
  /* Centring has finished. The squared-distance workspace now holds eigenvectors. */
  status = datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(fit.gram, n, n), 1e-12, 100, fit.eigenvalues,
                                            datamunge_mat_f64_of(square, n, n));
  if (status != DATAMUNGE_OK) goto done;
  coordinates(&fit, square);
  for (size_t i = 0; i < n; ++i) fit.kept_rows[i] = i;
done:
  datamunge_free(means);
  datamunge_free(square);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_MDSFit_clear(&fit);
  return status;
}

/** @brief Computes raw Euclidean or Manhattan distance between two complete rows. */
static double feature_distance(const double* a, const double* b, size_t n, datamunge_stats_DistanceMetric metric) {
  double sum = 0;
  if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
    for (size_t i = 0; i < n; ++i) {
      const double delta = a[i] - b[i];
      sum += delta * delta;
    }
    return sqrt(sum);
  }
  for (size_t i = 0; i < n; ++i) sum += fabs(a[i] - b[i]);
  return sum;
}

/** @brief Checks column buffers before reading the validity or values. */
static datamunge_status check_features(const double* const* values, size_t p, size_t nrows) {
  if (p > (size_t)PTRDIFF_MAX / sizeof(*values) || nrows > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MDS: features exceed storage capacity");
  if (!nrows) return DATAMUNGE_OK;
  if (!values) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: missing feature values");
  for (size_t j = 0; j < p; ++j)
    if (!values[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: missing feature values");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_mds(const double* const* values, const uint8_t* const* valid, size_t features,
    size_t nrows, const datamunge_stats_MDSOptions* options, datamunge_stats_MDSFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: missing result");
  *out = (datamunge_stats_MDSFit){0};
  DATAMUNGE_TRY(datamunge_stats_mds_check(features, options));
  DATAMUNGE_TRY(check_features(values, features, nrows));
  size_t* kept = datamunge_alloc(nrows * sizeof(*kept));
  if (!kept) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    size_t j = 0;
    while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
    if (j == features) kept[n++] = i;
  }
  double* x = NULL;
  double* distances = NULL;
  datamunge_status status;
  if (options->n_components >= n) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "MDS: n_components must be less than the number of complete observations");
    goto done;
  }
  if (oversized(n, n) || oversized(n, features)) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "MDS: dense workspace exceeds storage capacity");
    goto done;
  }
  x = datamunge_alloc(n * features * sizeof(double));
  distances = datamunge_alloc(n * n * sizeof(double));
  if (!x || !distances) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < features; ++j) {
      const double value = values[j][kept[i]];
      if (!isfinite(value)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: retained feature values must be finite");
        goto done;
      }
      x[i * features + j] = value;
    }
  for (size_t i = 0; i < n; ++i) {
    distances[i * n + i] = 0;
    for (size_t j = i + 1; j < n; ++j) {
      const double d = feature_distance(x + i * features, x + j * features, features, options->metric);
      distances[i * n + j] = distances[j * n + i] = d;
    }
  }
  status = datamunge_stats_mds_from_distances(datamunge_cmat_f64_of(distances, n, n), options->n_components, out);
  if (status == DATAMUNGE_OK) memcpy(out->kept_rows, kept, n * sizeof(*kept));
done:
  datamunge_free(distances);
  datamunge_free(x);
  datamunge_free(kept);
  return status;
}

/** @brief Returns the positive part with positive zero as the lower bound. */
static double positive_part(double value) {
  return value > 0 ? value : 0;
}

datamunge_status datamunge_stats_mds_spectrum(datamunge_cvec_f64 eigenvalues, size_t retained,
    datamunge_stats_MDSSpectrumRow* out) {
  if (retained > eigenvalues.size || (eigenvalues.size && (!eigenvalues.data || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS::spectrum: invalid spectrum or retained count");
  double positive = 0, absolute = 0, largest = 0;
  for (size_t i = 0; i < eigenvalues.size; ++i) {
    const double value = datamunge_cvec_f64_get(eigenvalues, i);
    positive += positive_part(value);
    absolute += fabs(value);
    if (largest < fabs(value)) largest = fabs(value);
  }
  double running = 0;
  for (size_t i = 0; i < eigenvalues.size; ++i) {
    const double value = datamunge_cvec_f64_get(eigenvalues, i);
    running += positive_part(value);
    out[i] = (datamunge_stats_MDSSpectrumRow){positive > 0 ? positive_part(value) / positive : 0,
        absolute > 0 ? fabs(value) / absolute : 0, positive > 0 ? running / positive : 0,
        i < retained ? 1.0 : 0.0, value < -1e-10 * largest ? 1.0 : 0.0};
  }
  return DATAMUNGE_OK;
}

/** @brief Validates common distance-diagnostic views and capacity for dense storage. */
static datamunge_status check_distances(datamunge_cmat_f64 dissimilarities, datamunge_cmat_f64 embedding) {
  const size_t n = embedding.rows;
  if (n < 2 || !embedding.cols || dissimilarities.rows != n || dissimilarities.cols != n ||
      !dissimilarities.data || !embedding.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS: inconsistent dissimilarity and embedding shapes");
  if (oversized(n, n) || oversized(n, embedding.cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MDS: diagnostic workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_mds_dimension_diagnostics(datamunge_cmat_f64 dissimilarities,
    datamunge_cmat_f64 embedding, datamunge_cvec_f64 eigenvalues, datamunge_stats_MDSDimensionRow* out) {
  DATAMUNGE_TRY(check_distances(dissimilarities, embedding));
  const size_t n = embedding.rows;
  if (!out || !eigenvalues.data || eigenvalues.size != n || embedding.cols >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS::dimension_diagnostics: inconsistent spectrum or output buffer");
  double* embedded2 = datamunge_calloc(n * n, sizeof(double));
  if (!embedded2) return no_memory();
  double positive = 0, absolute = 0, used = 0;
  long double spectral_norm2 = 0, original_norm2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double value = datamunge_cvec_f64_get(eigenvalues, i);
    positive += positive_part(value);
    absolute += fabs(value);
    spectral_norm2 += (long double)value * value;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double value = datamunge_cmat_f64_get(dissimilarities, i, j);
      original_norm2 += (long double)value * value;
    }
  for (size_t c = 0; c < embedding.cols; ++c) {
    used += positive_part(datamunge_cvec_f64_get(eigenvalues, c));
    long double residual = 0, spectral_error = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        const double delta = datamunge_cmat_f64_get(embedding, i, c) - datamunge_cmat_f64_get(embedding, j, c);
        embedded2[i * n + j] += delta * delta;
        const double error = sqrt(embedded2[i * n + j]) - datamunge_cmat_f64_get(dissimilarities, i, j);
        residual += (long double)error * error;
      }
    for (size_t i = 0; i < n; ++i) {
      const double value = datamunge_cvec_f64_get(eigenvalues, i);
      if (i > c || value < 0) spectral_error += (long double)value * value;
    }
    const long double pairs = (long double)n * (n - 1) / 2;
    const long double relative = spectral_norm2 > 0 ? sqrtl(spectral_error / spectral_norm2) : 0;
    const long double rmse = sqrtl(residual / pairs);
    const long double stress = original_norm2 > 0 ? sqrtl(residual / original_norm2) : 0;
    out[c] = (datamunge_stats_MDSDimensionRow){positive > 0 ? used / positive : 0,
        absolute > 0 ? used / absolute : 0, (double)spectral_error, (double)relative, (double)rmse, (double)stress};
  }
  datamunge_free(embedded2);
  return DATAMUNGE_OK;
}

/** @brief Computes one Euclidean distance in the requested coordinate prefix. */
static double embedded_distance(datamunge_cmat_f64 embedding, size_t i, size_t j, size_t dimensions) {
  double sum = 0;
  for (size_t c = 0; c < dimensions; ++c) {
    const double delta = datamunge_cmat_f64_get(embedding, i, c) - datamunge_cmat_f64_get(embedding, j, c);
    sum += delta * delta;
  }
  return sqrt(sum);
}

datamunge_status datamunge_stats_mds_pair_distances(datamunge_cmat_f64 dissimilarities, datamunge_cmat_f64 embedding,
    datamunge_cvec_sz kept_rows, size_t dimensions, datamunge_stats_MDSPair* out, size_t capacity) {
  if (dimensions > embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "MDS::pair_distances: too many dimensions");
  DATAMUNGE_TRY(check_distances(dissimilarities, embedding));
  const size_t n = embedding.rows;
  if (!out || !kept_rows.data || kept_rows.size != n || capacity < n * (n - 1) / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS::pair_distances: inconsistent indices or output buffer");
  if (!dimensions) dimensions = embedding.cols;
  size_t index = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double original = datamunge_cmat_f64_get(dissimilarities, i, j);
      const double embedded = embedded_distance(embedding, i, j, dimensions);
      out[index++] = (datamunge_stats_MDSPair){datamunge_cvec_sz_get(kept_rows, i), datamunge_cvec_sz_get(kept_rows, j),
          original, embedded, embedded - original};
    }
  return DATAMUNGE_OK;
}

/** @brief Labels the title and axes of a plot. */
static datamunge_status plot_text(datamunge_plot_PlotBuilder* plot, const char* title, const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title));
}

datamunge_status datamunge_stats_mds_plot_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t dimension_x, size_t dimension_y, const datamunge_text* labels, size_t label_count) {
  return datamunge_stats_detail_embedding_scatter(plot, embedding, dimension_x, dimension_y, labels, label_count, true,
                                                    "Multidimensional Scaling", "MDS::plot_embedding");
}

/** @brief Draws the Shepard scene from contiguous distance vectors. */
static datamunge_status shepard(datamunge_plot_PlotBuilder* plot, const double* original, const double* embedded,
    size_t n, double upper) {
  const double zero = 0;
  DATAMUNGE_TRY(datamunge_plot_points(plot, original, n, embedded, n, datamunge_text_of(""),
                                      datamunge_plot_class_color(0), 2.5));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, &zero, 1, &zero, 1, &upper, 1, &upper, 1,
                                       (datamunge_plot_RGB){90, 90, 90, 1}, 1));
  datamunge_plot_PlotSettings* settings = plot->vt->settings(plot->self);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, upper));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, upper));
  return plot_text(plot, "Shepard plot", "Input dissimilarity", "Embedded distance");
}

datamunge_status datamunge_stats_mds_plot_shepard(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 dissimilarities,
    datamunge_cmat_f64 embedding, size_t dimensions) {
  if (dimensions > embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "MDS::pair_distances: too many dimensions");
  DATAMUNGE_TRY(check_distances(dissimilarities, embedding));
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MDS::plot_shepard: missing plot builder");
  if (!dimensions) dimensions = embedding.cols;
  const size_t n = embedding.rows, pairs = n * (n - 1) / 2;
  double* original = datamunge_calloc(pairs, 2 * sizeof(double));
  if (!original) return no_memory();
  double* embedded = original + pairs;
  double largest_original = 0, largest_embedded = 0;
  size_t index = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double d = datamunge_cmat_f64_get(dissimilarities, i, j);
      const double e = embedded_distance(embedding, i, j, dimensions);
      if (index == 0 || largest_original < d) largest_original = d;
      if (index == 0 || largest_embedded < e) largest_embedded = e;
      original[index] = d;
      embedded[index++] = e;
    }
  const double largest = largest_original < largest_embedded ? largest_embedded : largest_original;
  const datamunge_status status = shepard(plot, original, embedded, pairs, largest > 0 ? 1.05 * largest : 1);
  datamunge_free(original);
  return status;
}
