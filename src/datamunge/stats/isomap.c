/** @file isomap.c
 *  @brief Union graph construction and geodesic scaling for Isomap.
 */
#include <datamunge/stats/isomap.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>

#include "detail/embedding_scatter.h"

#include <math.h>
#include <string.h>

/** @brief Checks storage for a dense double matrix. */
static int oversized(size_t rows, size_t cols) {
  return rows && cols > ((size_t)PTRDIFF_MAX / sizeof(double)) / rows;
}

/** @brief Reports an unsuccessful workspace allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Isomap: out of memory");
}

void datamunge_stats_IsomapGraph_clear(datamunge_stats_IsomapGraph* graph) {
  if (!graph) return;
  datamunge_free(graph->kept_rows);
  datamunge_free(graph->feature_values);
  datamunge_free(graph->distances);
  datamunge_free(graph->adjacency);
  datamunge_free(graph->neighbors);
  datamunge_free(graph->component_labels);
  datamunge_free(graph->component_sizes);
  *graph = (datamunge_stats_IsomapGraph){0};
}

void datamunge_stats_IsomapFit_clear(datamunge_stats_IsomapFit* fit) {
  if (!fit) return;
  datamunge_free(fit->geodesic);
  datamunge_free(fit->gram);
  datamunge_free(fit->eigenvalues);
  datamunge_free(fit->embedding);
  *fit = (datamunge_stats_IsomapFit){0};
}

datamunge_status datamunge_stats_isomap_check(size_t features, size_t neighbors, datamunge_stats_DistanceMetric metric) {
  if (!features) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: feature_columns must not be empty");
  if (neighbors < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: n_neighbors must be at least two");
  if (metric != DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN && metric != DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: unsupported distance metric");
  return DATAMUNGE_OK;
}

/** @brief Computes a feature distance with extended-precision differences and norms. */
static datamunge_status row_distance(datamunge_cmat_f64 values, size_t i, size_t j,
    datamunge_stats_DistanceMetric metric, double* out) {
  long double sum = 0;
  if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
    for (size_t c = 0; c < values.cols; ++c) {
      const long double delta = (long double)datamunge_cmat_f64_get(values, i, c) - datamunge_cmat_f64_get(values, j, c);
      sum = hypotl(sum, delta);
    }
  } else {
    for (size_t c = 0; c < values.cols; ++c) {
      const long double delta = (long double)datamunge_cmat_f64_get(values, i, c) - datamunge_cmat_f64_get(values, j, c);
      sum += fabsl(delta);
    }
  }
  *out = (double)sum;
  return isfinite(*out) ? DATAMUNGE_OK
      : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: feature distance exceeds finite range");
}

/** @brief Orders finite distances by value and then by index. */
static int nearer(const double* row, size_t a, size_t b) {
  return row[a] < row[b] || (row[a] == row[b] && a < b);
}

/** @brief Restores the max heap under a replacement candidate. */
static void sift(const double* row, size_t* heap, size_t i, size_t n, size_t candidate) {
  while (i < n / 2) {
    size_t child = 2 * i + 1;
    if (child + 1 < n && nearer(row, heap[child], heap[child + 1])) ++child;
    if (!nearer(row, candidate, heap[child])) break;
    heap[i] = heap[child];
    i = child;
  }
  heap[i] = candidate;
}

/** @brief Selects the k smallest finite distances in order, excluding the source. */
static void nearest(const double* row, size_t n, size_t exclude, size_t* heap, size_t k) {
  size_t j = 0;
  for (size_t i = 0; i < k; ++i, ++j) {
    if (j == exclude) ++j;
    heap[i] = j;
  }
  for (size_t i = k / 2; i-- > 0;) sift(row, heap, i, k, heap[i]);
  for (; j < n; ++j)
    if (j != exclude && nearer(row, j, heap[0])) sift(row, heap, 0, k, j);
  for (size_t i = k; i-- > 1;) {
    const size_t candidate = heap[i];
    heap[i] = heap[0];
    sift(row, heap, 0, i, candidate);
  }
}

/** @brief Labels components by breadth-first traversal in retained-row order. */
static datamunge_status components(datamunge_stats_IsomapGraph* graph) {
  const size_t n = graph->rows;
  size_t* queue = datamunge_alloc(n * sizeof(*queue));
  if (!queue) return no_memory();
  for (size_t i = 0; i < n; ++i) graph->component_labels[i] = n;
  for (size_t start = 0; start < n; ++start) {
    if (graph->component_labels[start] != n) continue;
    const size_t component = graph->components++;
    size_t count = 1;
    queue[0] = start;
    graph->component_labels[start] = component;
    for (size_t head = 0; head < count; ++head)
      for (size_t j = 0; j < n; ++j)
        if (graph->component_labels[j] == n && isfinite(graph->adjacency[queue[head] * n + j])) {
          graph->component_labels[j] = component;
          queue[count++] = j;
        }
    graph->component_sizes[component] = count;
  }
  datamunge_free(queue);
  return DATAMUNGE_OK;
}

/** @brief Allocates and fills geometry from complete rows. */
static datamunge_status graph_geometry(datamunge_stats_IsomapGraph* graph, const double* const* values,
    datamunge_stats_DistanceMetric metric) {
  const size_t n = graph->rows, p = graph->features, k = graph->n_neighbors;
  if (oversized(n, n) || oversized(n, p))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: dense workspace exceeds storage capacity");
  graph->feature_values = datamunge_alloc(n * p * sizeof(double));
  graph->distances = datamunge_alloc(n * n * sizeof(double));
  graph->adjacency = datamunge_alloc(n * n * sizeof(double));
  graph->neighbors = datamunge_alloc(n * k * sizeof(size_t));
  graph->component_labels = datamunge_alloc(n * sizeof(size_t));
  graph->component_sizes = datamunge_alloc(n * sizeof(size_t));
  if (!graph->feature_values || !graph->distances || !graph->adjacency || !graph->neighbors ||
      !graph->component_labels || !graph->component_sizes) return no_memory();
  for (size_t i = 0; i < n; ++i)
    for (size_t c = 0; c < p; ++c) {
      const double v = values[c][graph->kept_rows[i]];
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: retained features must be finite");
      graph->feature_values[i * p + c] = v;
    }
  const datamunge_cmat_f64 points = datamunge_cmat_f64_of(graph->feature_values, n, p);
  for (size_t i = 0; i < n; ++i) {
    graph->distances[i * n + i] = graph->adjacency[i * n + i] = 0;
    for (size_t j = i + 1; j < n; ++j) {
      double d;
      DATAMUNGE_TRY(row_distance(points, i, j, metric, &d));
      graph->distances[i * n + j] = graph->distances[j * n + i] = d;
      graph->adjacency[i * n + j] = graph->adjacency[j * n + i] = INFINITY;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    size_t* row = graph->neighbors + i * k;
    const double* distances = graph->distances + i * n;
    nearest(distances, n, i, row, k);
    for (size_t a = 0; a < k; ++a) {
      const size_t j = row[a];
      graph->adjacency[i * n + j] = graph->adjacency[j * n + i] = distances[j];
    }
  }
  return components(graph);
}

datamunge_status datamunge_stats_isomap_graph(const double* const* values, const uint8_t* const* valid, size_t features,
    size_t nrows, size_t neighbors, datamunge_stats_DistanceMetric metric, datamunge_stats_IsomapGraph* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing graph result");
  *out = (datamunge_stats_IsomapGraph){0};
  DATAMUNGE_TRY(datamunge_stats_isomap_check(features, neighbors, metric));
  if (nrows > (size_t)PTRDIFF_MAX / sizeof(size_t) || features > (size_t)PTRDIFF_MAX / sizeof(*values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: features exceed storage capacity");
  if (nrows) {
    if (!values) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing feature values");
    for (size_t j = 0; j < features; ++j)
      if (!values[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing feature values");
  }
  datamunge_stats_IsomapGraph graph = {.features = features, .n_neighbors = neighbors};
  graph.kept_rows = datamunge_alloc(nrows * sizeof(size_t));
  if (!graph.kept_rows) return no_memory();
  for (size_t i = 0; i < nrows; ++i) {
    size_t j = 0;
    while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
    if (j == features) graph.kept_rows[graph.rows++] = i;
  }
  const datamunge_status status = neighbors < graph.rows ? graph_geometry(&graph, values, metric)
      : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: n_neighbors must be less than the complete row count");
  if (status == DATAMUNGE_OK) *out = graph;
  else datamunge_stats_IsomapGraph_clear(&graph);
  return status;
}

/** @brief Computes Floyd–Warshall distances in the original loop order. */
static datamunge_status shortest_paths(datamunge_cmat_f64 adjacency, double* geo) {
  const size_t n = adjacency.rows;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) geo[i * n + j] = datamunge_cmat_f64_get(adjacency, i, j);
  for (size_t k = 0; k < n; ++k)
    for (size_t i = 0; i < n; ++i) {
      double* row = geo + i * n;
      const double ik = row[k];
      if (!isfinite(ik)) continue;
      for (size_t j = 0; j < n; ++j) {
        const double via = ik + geo[k * n + j];
        if (via < row[j]) row[j] = via;
      }
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double a = geo[i * n + j], b = geo[j * n + i];
      const double d = b < a ? b : a, square = d * d;
      if (!isfinite(d) || !isfinite(square) || (d > 0 && square == 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: squared shortest distances outside representable range");
      geo[i * n + j] = geo[j * n + i] = d;
    }
  return DATAMUNGE_OK;
}

/** @brief Double-centres squared geodesics and records the scale for the eigensolve. */
static datamunge_status center(datamunge_stats_IsomapFit* fit, long double* mean, double* scale) {
  const size_t n = fit->rows;
  long double grand = 0;
  *scale = 0;
  for (size_t i = 0; i < n; ++i) {
    long double v = 0;
    for (size_t j = 0; j < n; ++j) {
      const double d = fit->geodesic[i * n + j];
      v += (long double)d * d / n;
    }
    mean[i] = v;
    grand += mean[i] / n;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) {
      const double d = fit->geodesic[i * n + j];
      const double v = (double)(-.5L * ((long double)d * d - mean[i] - mean[j] + grand));
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: centred Gram entry exceeds finite range");
      fit->gram[i * n + j] = fit->gram[j * n + i] = v;
      if (*scale < fabs(v)) *scale = fabs(v);
    }
  return DATAMUNGE_OK;
}

/** @brief Clips negative inertia to positive zero. */
static double positive_part(double v) {
  return v > 0 ? v : 0;
}

/** @brief Rescales signed eigenvalues and forms coordinates from the positive modes. */
static datamunge_status coordinates(datamunge_stats_IsomapFit* fit, const double* vectors, double scale) {
  const size_t n = fit->rows, d = fit->dimensions;
  long double positive = 0, used = 0;
  for (size_t i = 0; i < n; ++i) {
    fit->eigenvalues[i] *= scale;
    if (!isfinite(fit->eigenvalues[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: eigenvalue exceeds finite range");
    positive += positive_part(fit->eigenvalues[i]);
  }
  for (size_t c = 0; c < d; ++c) {
    const double v = positive_part(fit->eigenvalues[c]);
    const double root = sqrt(v);
    used += v;
    for (size_t i = 0; i < n; ++i) fit->embedding[i * d + c] = vectors[i * n + c] * root;
  }
  fit->goodness_of_fit = positive > 0 ? (double)(used / positive) : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_isomap(datamunge_cmat_f64 adjacency, size_t components, size_t dimensions,
    datamunge_stats_IsomapFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing fit result");
  *out = (datamunge_stats_IsomapFit){0};
  const size_t n = adjacency.rows;
  if (!dimensions) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: n_components must be positive");
  if (dimensions >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: n_components must be less than the complete row count");
  if (components != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "Isomap: neighbor graph is disconnected (%zu components); inspect isomap_graph() before choosing a neighborhood", components);
  if (adjacency.cols != n || !adjacency.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: adjacency must be a square matrix");
  if (oversized(n, n)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: dense workspace exceeds storage capacity");
  datamunge_stats_IsomapFit fit = {.rows = n, .dimensions = dimensions};
  fit.geodesic = datamunge_alloc(n * n * sizeof(double));
  fit.gram = datamunge_alloc(n * n * sizeof(double));
  fit.eigenvalues = datamunge_alloc(n * sizeof(double));
  fit.embedding = datamunge_alloc(n * dimensions * sizeof(double));
  long double* means = datamunge_alloc(n * sizeof(long double));
  double* normalized = datamunge_alloc(n * n * sizeof(double));
  double* vectors = datamunge_alloc(n * n * sizeof(double));
  datamunge_status status;
  if (!fit.geodesic || !fit.gram || !fit.eigenvalues || !fit.embedding || !means || !normalized || !vectors) {
    status = no_memory();
    goto done;
  }
  status = shortest_paths(adjacency, fit.geodesic);
  if (status != DATAMUNGE_OK) goto done;
  double scale;
  status = center(&fit, means, &scale);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n * n; ++i) normalized[i] = scale > 0 ? fit.gram[i] / scale : fit.gram[i];
  status = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(normalized, n, n), fit.eigenvalues,
                                               datamunge_mat_f64_of(vectors, n, n));
  if (status == DATAMUNGE_OK) status = coordinates(&fit, vectors, scale);
done:
  datamunge_free(vectors);
  datamunge_free(normalized);
  datamunge_free(means);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_IsomapFit_clear(&fit);
  return status;
}

/** @brief Checks common graph view constraints before traversal. */
static datamunge_status check_graph(const datamunge_stats_IsomapGraphView* graph) {
  if (!graph || graph->adjacency.rows != graph->kept_rows.size || graph->adjacency.cols != graph->kept_rows.size ||
      (graph->kept_rows.size && (!graph->adjacency.data || !graph->kept_rows.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: inconsistent graph view");
  if (oversized(graph->kept_rows.size, graph->kept_rows.size))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: graph exceeds storage capacity");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_isomap_graph_summary(const datamunge_stats_IsomapGraphView* graph,
    datamunge_stats_IsomapGraphSummary* out) {
  DATAMUNGE_TRY(check_graph(graph));
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing graph summary");
  const size_t n = graph->kept_rows.size;
  datamunge_stats_IsomapGraphSummary summary = {.min_degree = n};
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t degree = 0;
    for (size_t j = 0; j < n; ++j) {
      const double value = datamunge_cmat_f64_get(graph->adjacency, i, j);
      if (i != j && isfinite(value)) {
        ++degree;
        if (summary.longest < value) summary.longest = value;
      }
    }
    if (summary.min_degree > degree) summary.min_degree = degree;
    if (summary.max_degree < degree) summary.max_degree = degree;
    total += degree;
  }
  summary.edges = total / 2;
  summary.mean_degree = n ? (double)total / (double)n : NAN;
  *out = summary;
  return DATAMUNGE_OK;
}

/** @brief Tests directed membership in the supplied neighbour row. */
static int contains(datamunge_cvec_sz row, size_t target) {
  for (size_t i = 0; i < row.size; ++i) if (datamunge_cvec_sz_get(row, i) == target) return 1;
  return 0;
}

datamunge_status datamunge_stats_isomap_edges(const datamunge_stats_IsomapGraphView* graph,
    datamunge_stats_IsomapEdge* out, size_t capacity) {
  DATAMUNGE_TRY(check_graph(graph));
  const size_t n = graph->kept_rows.size;
  if (n && !graph->neighbors) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing neighbor views");
  for (size_t i = 0; i < n; ++i)
    if (graph->neighbors[i].size && !graph->neighbors[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing neighbor indices");
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double value = datamunge_cmat_f64_get(graph->adjacency, i, j);
      if (!isfinite(value)) continue;
      if (next == capacity || !out) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: too few edge output slots");
      out[next++] = (datamunge_stats_IsomapEdge){datamunge_cvec_sz_get(graph->kept_rows, i),
          datamunge_cvec_sz_get(graph->kept_rows, j), value,
          contains(graph->neighbors[i], j) && contains(graph->neighbors[j], i) ? 1.0 : 0.0};
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_isomap_spectrum(datamunge_cvec_f64 eigenvalues, datamunge_stats_IsomapSpectrumRow* out) {
  if (eigenvalues.size && (!eigenvalues.data || !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing spectrum buffer");
  long double positive = 0, used = 0;
  double largest = 0;
  for (size_t i = 0; i < eigenvalues.size; ++i) {
    const double v = datamunge_cvec_f64_get(eigenvalues, i);
    positive += positive_part(v);
    if (largest < fabs(v)) largest = fabs(v);
  }
  for (size_t i = 0; i < eigenvalues.size; ++i) {
    const double v = datamunge_cvec_f64_get(eigenvalues, i);
    used += positive_part(v);
    out[i] = (datamunge_stats_IsomapSpectrumRow){positive > 0 ? (double)(positive_part(v) / positive) : 0,
        positive > 0 ? (double)(used / positive) : 0, v < -1e-10 * largest ? 1.0 : 0.0};
  }
  return DATAMUNGE_OK;
}

/** @brief Checks distance and embedding shapes before pair diagnostics. */
static datamunge_status check_embedding(datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding) {
  const size_t n = geodesic.rows;
  if (n < 2 || geodesic.cols != n || embedding.rows != n || !embedding.cols || !geodesic.data || !embedding.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: inconsistent embedding and geodesic views");
  if (oversized(n, n) || oversized(n, embedding.cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: pair workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

/** @brief Computes the Pearson correlation from extended-precision centred products. */
static double correlation(const double* x, const double* y, size_t n) {
  long double mx = 0, my = 0;
  for (size_t i = 0; i < n; ++i) {
    mx += (long double)x[i] / n;
    my += (long double)y[i] / n;
  }
  long double xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double a = x[i] - mx, b = y[i] - my;
    xx += a * a;
    yy += b * b;
    xy += a * b;
  }
  if (xx == 0 || yy == 0) return nan("");
  const long double dx = sqrtl(xx), dy = sqrtl(yy);
  const double v = (double)(xy / dx / dy);
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

/** @brief Scores distance residuals relative to the length of the reference vector. */
static double relative_error(const double* estimate, const double* reference, size_t n) {
  long double error = 0, norm = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double d = (long double)estimate[i] - reference[i];
    error += d * d;
    norm += (long double)reference[i] * reference[i];
  }
  if (norm > 0) {
    const long double ratio = error / norm;
    return (double)sqrtl(ratio);
  }
  return error == 0 ? 0 : INFINITY;
}

datamunge_status datamunge_stats_isomap_dimension_diagnostics(datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding,
    datamunge_cvec_f64 eigenvalues, datamunge_stats_IsomapDimensionRow* out) {
  DATAMUNGE_TRY(check_embedding(geodesic, embedding));
  const size_t n = embedding.rows;
  if (!out || !eigenvalues.data || eigenvalues.size != n || embedding.cols > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: inconsistent spectrum or diagnostic buffer");
  const size_t pairs = n * (n - 1) / 2;
  double* reference = datamunge_alloc(pairs * sizeof(double));
  double* distances = datamunge_calloc(pairs, sizeof(double));
  if (!reference || !distances) {
    datamunge_free(reference);
    datamunge_free(distances);
    return no_memory();
  }
  long double positive = 0, absolute = 0, negative = 0, norm2 = 0, used = 0;
  for (size_t i = 0; i < n; ++i) {
    const double v = datamunge_cvec_f64_get(eigenvalues, i);
    positive += positive_part(v);
    absolute += fabs(v);
    negative += positive_part(-v);
    norm2 += (long double)v * v;
  }
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) reference[next++] = datamunge_cmat_f64_get(geodesic, i, j);
  for (size_t c = 0; c < embedding.cols; ++c) {
    used += positive_part(datamunge_cvec_f64_get(eigenvalues, c));
    long double error = 0, spectral_error = 0;
    size_t pair = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        const double delta = datamunge_cmat_f64_get(embedding, i, c) - datamunge_cmat_f64_get(embedding, j, c);
        distances[pair] = hypot(distances[pair], delta);
        const double residual = distances[pair] - reference[pair];
        const long double wide = residual;
        error += wide * wide;
        ++pair;
      }
    for (size_t i = 0; i < n; ++i) {
      const double v = datamunge_cvec_f64_get(eigenvalues, i);
      if (i > c || v < 0) spectral_error += (long double)v * v;
    }
    const double r = correlation(reference, distances, pairs);
    const long double strain = norm2 > 0 ? sqrtl(spectral_error / norm2) : 0;
    const long double rmse = sqrtl(error / pairs);
    out[c] = (datamunge_stats_IsomapDimensionRow){positive > 0 ? (double)(used / positive) : 0,
        absolute > 0 ? (double)(negative / absolute) : 0, (double)strain, (double)rmse,
        relative_error(distances, reference, pairs), 1 - r * r};
  }
  datamunge_free(distances);
  datamunge_free(reference);
  return DATAMUNGE_OK;
}

/** @brief Computes a pair distance in a fitted coordinate prefix. */
static double projected(datamunge_cmat_f64 embedding, size_t i, size_t j, size_t dimensions) {
  double d = 0;
  for (size_t c = 0; c < dimensions; ++c)
    d = hypot(d, datamunge_cmat_f64_get(embedding, i, c) - datamunge_cmat_f64_get(embedding, j, c));
  return d;
}

datamunge_status datamunge_stats_isomap_pairs(const datamunge_stats_IsomapGraphView* graph, datamunge_cmat_f64 geodesic,
    datamunge_cmat_f64 embedding, size_t dimensions, datamunge_stats_IsomapPair* out, size_t capacity) {
  if (dimensions > embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Isomap::pair_distances: prefix out of range");
  DATAMUNGE_TRY(check_embedding(geodesic, embedding));
  DATAMUNGE_TRY(check_graph(graph));
  const size_t n = geodesic.rows;
  if (!out || graph->kept_rows.size != n || !graph->distances.data || graph->distances.rows != n || graph->distances.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: inconsistent pair buffers");
  if (capacity < n * (n - 1) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: too few pair output slots");
  if (!dimensions) dimensions = embedding.cols;
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      out[next++] = (datamunge_stats_IsomapPair){datamunge_cvec_sz_get(graph->kept_rows, i),
          datamunge_cvec_sz_get(graph->kept_rows, j), datamunge_cmat_f64_get(graph->distances, i, j),
          datamunge_cmat_f64_get(geodesic, i, j), projected(embedding, i, j, dimensions)};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_isomap_reference(const datamunge_stats_IsomapGraphView* graph,
    datamunge_cmat_f64 geodesic, datamunge_cmat_f64 embedding, datamunge_cmat_f64 reference, datamunge_stats_IsomapReference* out) {
  DATAMUNGE_TRY(check_embedding(geodesic, embedding));
  DATAMUNGE_TRY(check_graph(graph));
  const size_t n = geodesic.rows, pairs = n * (n - 1) / 2;
  if (!out || graph->kept_rows.size != n || reference.rows != n || !reference.cols || !reference.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: inconsistent reference coordinates");
  if (oversized(n, reference.cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Isomap: reference exceeds storage capacity");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < reference.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(reference, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: retained reference coordinates must be finite and complete");
  double* truth = datamunge_calloc(pairs, 3 * sizeof(double));
  if (!truth) return no_memory();
  double* geo = truth + pairs;
  double* embedded = geo + pairs;
  double stretch = 0;
  size_t next = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      double d;
      status = row_distance(reference, i, j, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, &d);
      if (status != DATAMUNGE_OK) goto done;
      const double edge = datamunge_cmat_f64_get(graph->adjacency, i, j);
      if (isfinite(edge)) {
        const double ratio = edge > 0 ? d / edge : d == 0 ? 0 : INFINITY;
        if (stretch < ratio) stretch = ratio;
      }
      truth[next] = d;
      geo[next] = datamunge_cmat_f64_get(geodesic, i, j);
      embedded[next++] = projected(embedding, i, j, embedding.cols);
    }
  *out = (datamunge_stats_IsomapReference){pairs, relative_error(geo, truth, pairs), relative_error(embedded, truth, pairs),
      correlation(geo, truth, pairs), correlation(embedded, truth, pairs), stretch};
done:
  datamunge_free(truth);
  return status;
}

/** @brief Sets the title and axis labels of a diagnostic scene. */
static datamunge_status decorate(datamunge_plot_PlotBuilder* plot, const char* title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_isomap_plot_graph(datamunge_plot_PlotBuilder* plot, const datamunge_stats_IsomapGraphView* graph,
    size_t x, size_t y, datamunge_text x_label, datamunge_text y_label) {
  DATAMUNGE_TRY(check_graph(graph));
  if (x >= graph->features.cols || y >= graph->features.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "IsomapGraph::plot: feature index out of range");
  const size_t n = graph->kept_rows.size;
  if (!plot || !plot->vt || graph->features.rows != n || (n && !graph->features.data) ||
      graph->component_labels.size != n || (n && !graph->component_labels.data) || graph->components > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IsomapGraph::plot: inconsistent graph buffers");
  size_t edges = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) edges += isfinite(datamunge_cmat_f64_get(graph->adjacency, i, j)) != 0;
  double* segments = datamunge_calloc(edges, 4 * sizeof(double));
  double* points = datamunge_calloc(n, 2 * sizeof(double));
  datamunge_status status;
  if (!segments || !points) { status = no_memory(); goto done; }
  double *x0 = segments, *y0 = x0 + edges, *x1 = y0 + edges, *y1 = x1 + edges, *py = points + n;
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      if (isfinite(datamunge_cmat_f64_get(graph->adjacency, i, j))) {
        x0[next] = datamunge_cmat_f64_get(graph->features, i, x);
        y0[next] = datamunge_cmat_f64_get(graph->features, i, y);
        x1[next] = datamunge_cmat_f64_get(graph->features, j, x);
        y1[next++] = datamunge_cmat_f64_get(graph->features, j, y);
      }
  status = datamunge_plot_segments(plot, x0, edges, y0, edges, x1, edges, y1, edges, (datamunge_plot_RGB){148, 163, 184, 1}, 1);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < graph->components; ++c) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i)
      if (datamunge_cvec_sz_get(graph->component_labels, i) == c) {
        points[count] = datamunge_cmat_f64_get(graph->features, i, x);
        py[count++] = datamunge_cmat_f64_get(graph->features, i, y);
      }
    char label[40];
    datamunge_text_snprintf(label, sizeof(label), "component %zu", c + 1);
    status = datamunge_plot_points(plot, points, count, py, count, datamunge_text_of(label), datamunge_plot_class_color(c), 4);
    if (status != DATAMUNGE_OK) goto done;
    status = datamunge_plot_marker(plot, datamunge_plot_class_marker(c));
    if (status != DATAMUNGE_OK) goto done;
  }
  status = decorate(plot, "Union-kNN graph", x_label, y_label);
done:
  datamunge_free(points);
  datamunge_free(segments);
  return status;
}

datamunge_status datamunge_stats_isomap_plot_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t x, size_t y, const datamunge_text* labels, size_t label_count) {
  if (x >= embedding.cols || y >= embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Isomap::plot_embedding: axis out of range");
  if ((labels && label_count != embedding.rows) || (!labels && label_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap::plot_embedding: labels must align to retained rows");
  return datamunge_stats_detail_embedding_scatter(plot, embedding, x, y, labels, label_count, true, "Isomap", "Isomap::plot_embedding");
}

/** @brief Adds a scatter and equality segment with common axis limits. */
static datamunge_status shepard(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n, double upper) {
  const double zero = 0;
  DATAMUNGE_TRY(datamunge_plot_points(plot, x, n, y, n, datamunge_text_of(""), datamunge_plot_class_color(0), 2.5));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, &zero, 1, &zero, 1, &upper, 1, &upper, 1, (datamunge_plot_RGB){90, 90, 90, 1}, 1));
  datamunge_plot_PlotSettings* settings = plot->vt->settings(plot->self);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, upper));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, upper));
  return decorate(plot, "Isomap Shepard plot", datamunge_text_of("Graph-geodesic distance"), datamunge_text_of("Embedded distance"));
}

datamunge_status datamunge_stats_isomap_plot_shepard(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 geodesic,
    datamunge_cmat_f64 embedding, size_t dimensions) {
  if (dimensions > embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Isomap::pair_distances: prefix out of range");
  DATAMUNGE_TRY(check_embedding(geodesic, embedding));
  if (!plot || !plot->vt) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Isomap: missing plot builder");
  if (!dimensions) dimensions = embedding.cols;
  const size_t n = geodesic.rows, pairs = n * (n - 1) / 2;
  double* x = datamunge_calloc(pairs, 2 * sizeof(double));
  if (!x) return no_memory();
  double* y = x + pairs;
  double max_x = 0, max_y = 0;
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double a = datamunge_cmat_f64_get(geodesic, i, j), b = projected(embedding, i, j, dimensions);
      if (!next || max_x < a) max_x = a;
      if (!next || max_y < b) max_y = b;
      x[next] = a;
      y[next++] = b;
    }
  const double max = max_x < max_y ? max_y : max_x;
  const datamunge_status status = shepard(plot, x, y, pairs, max > 0 ? max * 1.05 : 1);
  datamunge_free(x);
  return status;
}
