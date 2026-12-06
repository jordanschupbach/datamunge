/** @file spectral_clustering.c
 *  @brief Weighted normalized graph embedding and k-means partitions.
 */
#include <datamunge/stats/spectral_clustering.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/knn_graph.h>

#include <float.h>
#include <math.h>

void datamunge_stats_SpectralClusteringFit_clear(datamunge_stats_SpectralClusteringFit* fit) {
  if (fit) {
    datamunge_free(fit->eigenvalues);
    datamunge_free(fit->embedding);
    datamunge_free(fit->labels);
    *fit = (datamunge_stats_SpectralClusteringFit){0};
  }
}

/** @brief Reports an allocation failure in the graph or embedding workspaces. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "spectral clustering: out of memory");
}

/** @brief Checks cluster controls and capacity for a dense n-by-n long-double array. */
static datamunge_status check_options(size_t n, const datamunge_stats_KMeansOptions* options) {
  if (!options || options->n_clusters == 0 || options->n_clusters > n || options->n_init == 0 ||
      options->max_iterations == 0 || !(options->tolerance > 0) || !isfinite(options->tolerance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: invalid clustering controls");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(long double)) / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral clustering: affinity workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

/** @brief Averages nonnegative values with the rounding order of std::midpoint. */
static long double midpoint(double left, double right) {
  const long double a = left, b = right;
  const long double low = LDBL_MIN * 2, high = LDBL_MAX / 2;
  if (a <= high && b <= high) return (a + b) / 2;
  if (a < low) return a + b / 2;
  if (b < low) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Checks the diagonal and symmetric nonnegative weights and mirrors their averages. */
static datamunge_status copy_affinity(datamunge_cmat_f64 input, long double* weights) {
  const size_t n = input.rows;
  for (size_t i = 0; i < n; ++i) {
    if (datamunge_cmat_f64_get(input, i, i) != 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: affinity diagonal must be zero");
    weights[i * n + i] = 0;
    for (size_t j = 0; j < i; ++j) {
      const double a = datamunge_cmat_f64_get(input, i, j), b = datamunge_cmat_f64_get(input, j, i);
      if (!isfinite(a) || !isfinite(b) || a < 0 || b < 0 || fabs(a - b) > 64 * DBL_EPSILON * (a < b ? b : a))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "spectral clustering: affinities must be finite, nonnegative and symmetric");
      const long double weight = midpoint(a, b);
      weights[i * n + j] = weights[j * n + i] = weight;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Walks connected components in vertex order with a caller-owned queue of length n. */
static size_t component_labels(const long double* weights, size_t n, size_t* labels, size_t* queue) {
  for (size_t i = 0; i < n; ++i) labels[i] = n;
  size_t count = 0;
  for (size_t start = 0; start < n; ++start) {
    if (labels[start] != n) continue;
    labels[start] = count;
    size_t tail = 1;
    queue[0] = start;
    for (size_t head = 0; head < tail; ++head) {
      const long double* row = weights + queue[head] * n;
      for (size_t next = 0; next < n; ++next) {
        if (labels[next] == n && row[next] > 0) {
          labels[next] = count;
          queue[tail++] = next;
        }
      }
    }
    ++count;
  }
  return count;
}

/** @brief Converts weights in place to the normalized Laplacian using two n-element work vectors. */
static void normalize_laplacian(long double* matrix, size_t n, long double* root_scale, long double* root_sum) {
  for (size_t i = 0; i < n; ++i) {
    long double* row = matrix + i * n;
    long double largest = 0;
    for (size_t j = 0; j < n; ++j)
      if (largest < row[j]) largest = row[j];
    if (largest > 0) {
      root_scale[i] = sqrtl(largest);
      long double sum = 0;
      for (size_t j = 0; j < n; ++j) sum += row[j] / largest;
      root_sum[i] = sqrtl(sum);
      row[i] = 1;
    }
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j) {
      if (matrix[i * n + j] == 0) continue;
      const long double root = sqrtl(matrix[i * n + j]);
      matrix[i * n + j] = matrix[j * n + i] =
          -((root / root_scale[i]) / root_sum[i]) * ((root / root_scale[j]) / root_sum[j]);
    }
}

/** @brief Orients the lowest eigenvectors and normalizes the output rows. */
static datamunge_status select_embedding(const long double* values, const long double* vectors,
                                         datamunge_stats_SpectralClusteringFit* fit) {
  const size_t n = fit->vertices, k = fit->clusters;
  for (size_t j = 0; j < k; ++j) {
    const size_t index = n - 1 - j;
    const long double value = values[index];
    fit->eigenvalues[j] = j < fit->connected_components ? 0 : (double)(value < 0 ? 0 : (value > 2 ? 2 : value));
    long double largest = 0;
    for (size_t i = 0; i < n; ++i)
      if (fabsl(vectors[i * n + index]) > fabsl(largest)) largest = vectors[i * n + index];
    const int orientation = signbit(largest) ? -1 : 1;
    for (size_t i = 0; i < n; ++i) fit->embedding[i * k + j] = (double)(orientation * vectors[i * n + index]);
  }
  for (size_t i = 0; i < n; ++i) {
    double* row = fit->embedding + i * k;
    long double norm = 0;
    for (size_t j = 0; j < k; ++j) {
      const long double value = row[j];
      norm = hypotl(norm, value);
    }
    if (!(norm > 0))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spectral clustering: embedding contains a zero row");
    for (size_t j = 0; j < k; ++j) row[j] = (double)(row[j] / norm);
  }
  return DATAMUNGE_OK;
}

/** @brief Builds an embedding from the dense Laplacian using the native long-double eigensolver. */
static datamunge_status embed(long double* matrix, datamunge_stats_SpectralClusteringFit* fit) {
  const size_t n = fit->vertices;
  long double* vectors = datamunge_alloc(n * n * sizeof(*vectors));
  long double* work = datamunge_alloc(2 * n * sizeof(*work));
  datamunge_status status = DATAMUNGE_OK;
  if (!vectors || !work) {
    status = no_memory();
  } else {
    normalize_laplacian(matrix, n, work, work + n);
    status = datamunge_linalg_symmetric_eigen_ld(datamunge_cmat_ld_of(matrix, n, n), work,
                                               datamunge_mat_ld_of(vectors, n, n));
    if (status == DATAMUNGE_OK) status = select_embedding(work, vectors, fit);
  }
  datamunge_free(work);
  datamunge_free(vectors);
  return status;
}

/** @brief Runs k-means on the embedding and numbers its clusters by first occurrence. */
static datamunge_status partition(datamunge_stats_SpectralClusteringFit* fit,
                                 const datamunge_stats_KMeansOptions* options, size_t* order) {
  const size_t n = fit->vertices, k = fit->clusters;
  double* columns = datamunge_alloc(n * k * sizeof(*columns));
  const double** values = datamunge_alloc(k * sizeof(*values));
  datamunge_stats_KMeansResult result = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!columns || !values) {
    status = no_memory();
    goto done;
  }
  for (size_t j = 0; j < k; ++j) {
    values[j] = columns + j * n;
    order[j] = k;
    for (size_t i = 0; i < n; ++i) columns[j * n + i] = fit->embedding[i * k + j];
  }
  status = datamunge_stats_kmeans_fit(values, NULL, k, n, options, &result);
  if (status == DATAMUNGE_OK) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
      const size_t label = result.labels[i];
      if (order[label] == k) order[label] = count++;
      fit->labels[i] = order[label];
    }
    if (count != k)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spectral clustering: k-means produced an empty cluster");
  }
done:
  datamunge_stats_KMeansResult_free(&result);
  datamunge_free(values);
  datamunge_free(columns);
  return status;
}

datamunge_status datamunge_stats_fit_spectral_clustering(datamunge_cmat_f64 affinity,
    const datamunge_stats_KMeansOptions* options, datamunge_stats_SpectralClusteringFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: missing result");
  *out = (datamunge_stats_SpectralClusteringFit){0};
  const size_t n = affinity.rows;
  if (n == 0 || n != affinity.cols || !affinity.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: affinity must be nonempty and square");
  datamunge_status status = check_options(n, options);
  if (status != DATAMUNGE_OK) return status;
  const size_t k = options->n_clusters;
  datamunge_stats_SpectralClusteringFit fit = {.vertices = n, .clusters = k};
  long double* matrix = datamunge_alloc(n * n * sizeof(*matrix));
  size_t* queue = NULL;
  status = matrix ? copy_affinity(affinity, matrix) : no_memory();
  if (status != DATAMUNGE_OK) goto done;

  fit.labels = datamunge_alloc(n * sizeof(*fit.labels));
  queue = datamunge_alloc(n * sizeof(*queue));
  if (!fit.labels || !queue) {
    status = no_memory();
    goto done;
  }
  fit.connected_components = component_labels(matrix, n, fit.labels, queue);
  if (fit.connected_components > k) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: more connected components than clusters");
    goto done;
  }
  fit.eigenvalues = datamunge_calloc(k, sizeof(*fit.eigenvalues));
  fit.embedding = datamunge_calloc(n * k, sizeof(*fit.embedding));
  if (!fit.eigenvalues || !fit.embedding) {
    status = no_memory();
    goto done;
  }
  if (fit.connected_components == k) {
    for (size_t i = 0; i < n; ++i) fit.embedding[i * k + fit.labels[i]] = 1;
  } else {
    status = embed(matrix, &fit);
    if (status == DATAMUNGE_OK) status = partition(&fit, options, queue);
  }
done:
  datamunge_free(matrix);
  datamunge_free(queue);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_SpectralClusteringFit_clear(&fit);
  return status;
}

datamunge_status datamunge_stats_fit_spectral_clustering_knn(datamunge_cmat_f64 observations,
    size_t neighbors, const datamunge_stats_KMeansOptions* options, datamunge_stats_SpectralClusteringFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: missing result");
  *out = (datamunge_stats_SpectralClusteringFit){0};
  const size_t n = observations.rows, p = observations.cols;
  if (p == 0 || neighbors == 0 || neighbors >= n || !observations.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: invalid observations or neighbor count");
  datamunge_status status = check_options(n, options);
  if (status != DATAMUNGE_OK) return status;
  if (p > ((size_t)PTRDIFF_MAX / sizeof(double)) / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spectral clustering: observation workspace exceeds storage capacity");
  double scale = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const double value = datamunge_cmat_f64_get(observations, i, j);
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spectral clustering: observations must be finite");
      if (scale < fabs(value)) scale = fabs(value);
    }
  if (scale == 0) scale = 1;
  double* coordinates = datamunge_alloc(n * p * sizeof(*coordinates));
  datamunge_cvec_f64* points = datamunge_alloc(n * sizeof(*points));
  datamunge_stats_KnnGraph graph = {0};
  double* affinity = NULL;
  if (!coordinates || !points) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    points[i] = datamunge_cvec_f64_of(coordinates + i * p, p);
    for (size_t j = 0; j < p; ++j) coordinates[i * p + j] = datamunge_cmat_f64_get(observations, i, j) / scale;
  }
  status = datamunge_stats_KnnGraph_build(points, n, neighbors, &graph);
  if (status != DATAMUNGE_OK) goto done;
  affinity = datamunge_calloc(n * n, sizeof(*affinity));
  if (!affinity) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = graph.row_start[i]; j < graph.row_start[i + 1]; ++j) affinity[i * n + graph.neighbors[j]] = 1;
  status = datamunge_stats_fit_spectral_clustering(datamunge_cmat_f64_of(affinity, n, n), options, out);
done:
  datamunge_stats_KnnGraph_clear(&graph);
  datamunge_free(affinity);
  datamunge_free(points);
  datamunge_free(coordinates);
  return status;
}
