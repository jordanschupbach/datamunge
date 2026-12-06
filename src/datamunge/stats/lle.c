/** @file lle.c
 *  @brief Locally linear embedding, reconstruction weights, and graph diagnostics.
 */
#include <datamunge/stats/lle.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include "detail/embedding_scatter.h"
#include "detail/knn_search.h"
#include "detail/lle_cost.h"

#include <limits.h>
#include <math.h>
#include <string.h>

/** @brief Reports an allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "LLE: out of memory");
}

/** @brief Checks double-matrix dimensions against addressable storage. */
static int oversized(size_t rows, size_t cols) {
  return rows && cols > ((size_t)PTRDIFF_MAX / sizeof(double)) / rows;
}

void datamunge_stats_LLEFit_clear(datamunge_stats_LLEFit* fit) {
  if (!fit) return;
  datamunge_free(fit->kept_rows);
  datamunge_free(fit->neighbors);
  datamunge_free(fit->weights);
  datamunge_free(fit->reconstruction_errors);
  datamunge_free(fit->component_labels);
  datamunge_free(fit->eigenvalues);
  datamunge_free(fit->embedding);
  *fit = (datamunge_stats_LLEFit){0};
}

datamunge_status datamunge_stats_lle_check(size_t features, const datamunge_stats_LLEOptions* options) {
  if (!features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: feature_columns must not be empty");
  if (!options)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: missing options");
  if (!options->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: n_components must be at least 1");
  if (options->n_neighbors < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: n_neighbors must be at least 2");
  if (options->regularization < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: regularization must be non-negative");
  if (options->n_components >= options->n_neighbors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: n_components must be less than n_neighbors");
  return DATAMUNGE_OK;
}

/** @brief Scratch local Gram matrix, permutation and right side reused across rows. */
typedef struct WeightWork {
  double* gram; /**< k by k local Gram matrix, also used for in-place LU. */
  size_t* pivots; /**< k row permutation indices. */
  double* ones; /**< k unit entries of the right side. */
} WeightWork;

/** @brief Allocates the reconstruction work buffers and initializes the right side. */
static datamunge_status weight_work_init(WeightWork* work, size_t k) {
  if (oversized(k, k))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLE: reconstruction workspace exceeds storage capacity");
  work->gram = datamunge_alloc(k * k * sizeof(double));
  work->pivots = datamunge_alloc(k * sizeof(size_t));
  work->ones = datamunge_alloc(k * sizeof(double));
  if (!work->gram || !work->pivots || !work->ones) return no_memory();
  for (size_t i = 0; i < k; ++i) work->ones[i] = 1;
  return DATAMUNGE_OK;
}

/** @brief Releases reconstruction work buffers after success or partial allocation. */
static void weight_work_clear(WeightWork* work) {
  datamunge_free(work->ones);
  datamunge_free(work->pivots);
  datamunge_free(work->gram);
}

/** @brief Computes regularized affine weights with already validated views and workspace. */
static datamunge_status reconstruction(datamunge_cvec_f64 point, const datamunge_cvec_f64* neighbors,
    double regularization, datamunge_vec_f64 out, WeightWork* work) {
  const size_t k = out.size;
  double* gram = work->gram;
  for (size_t a = 0; a < k; ++a)
    for (size_t b = a; b < k; ++b) {
      double dot = 0;
      for (size_t f = 0; f < point.size; ++f) {
        const double origin = datamunge_cvec_f64_get(point, f);
        dot += (origin - datamunge_cvec_f64_get(neighbors[a], f)) * (origin - datamunge_cvec_f64_get(neighbors[b], f));
      }
      gram[a * k + b] = gram[b * k + a] = dot;
    }
  double trace = 0;
  for (size_t i = 0; i < k; ++i) trace += gram[i * k + i];
  if (trace != 0) {
    const double ridge = regularization * trace;
    for (size_t i = 0; i < k; ++i) gram[i * k + i] += ridge;
    int singular = 0;
    const datamunge_mat_f64 lu = datamunge_mat_f64_of(gram, k, k);
    DATAMUNGE_TRY(datamunge_linalg_lu_f64(lu, work->pivots, &singular));
    if (!singular) {
      DATAMUNGE_TRY(datamunge_linalg_LUDecomposition_solve_f64(datamunge_mat_f64_const(lu), work->pivots, singular,
          datamunge_cvec_f64_of(work->ones, k), out));
      double sum = 0;
      for (size_t i = 0; i < k; ++i) sum += *datamunge_vec_f64_at(out, i);
      if (isfinite(sum) && sum != 0) {
        for (size_t i = 0; i < k; ++i) *datamunge_vec_f64_at(out, i) /= sum;
        return DATAMUNGE_OK;
      }
    }
  }
  const double equal = 1.0 / (double)k;
  for (size_t i = 0; i < k; ++i) *datamunge_vec_f64_at(out, i) = equal;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lle_reconstruction_weights(datamunge_cvec_f64 point, const datamunge_cvec_f64* neighbors,
    size_t count, double regularization, datamunge_vec_f64 out) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lle_reconstruction_weights: no neighbours");
  if (regularization < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lle_reconstruction_weights: regularization must be non-negative");
  if (!neighbors || (point.size && !point.data) || !out.data || out.size != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lle_reconstruction_weights: missing or mismatched buffers");
  if (oversized(count, count))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLE: reconstruction workspace exceeds storage capacity");
  for (size_t i = 0; i < count; ++i)
    if (neighbors[i].size != point.size || (point.size && !neighbors[i].data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lle_reconstruction_weights: dimensions differ");
  WeightWork work = {0};
  datamunge_status status = weight_work_init(&work, count);
  if (status == DATAMUNGE_OK) status = reconstruction(point, neighbors, regularization, out, &work);
  weight_work_clear(&work);
  return status;
}

/** @brief Validates the borrowed feature arrays before scanning complete rows. */
static datamunge_status check_features(const double* const* values, size_t p, size_t nrows) {
  if (p > (size_t)PTRDIFF_MAX / sizeof(*values) || nrows > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLE: features exceed storage capacity");
  if (!nrows) return DATAMUNGE_OK;
  if (!values) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: missing feature values");
  for (size_t j = 0; j < p; ++j)
    if (!values[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: missing feature values");
  return DATAMUNGE_OK;
}

/** @brief Fills the nearest-neighbour rows using the existing exact search. */
static datamunge_status nearest(datamunge_cmat_f64 x, datamunge_stats_DistanceMetric metric, size_t k, size_t* neighbors) {
  double* unity = datamunge_alloc(x.cols * sizeof(double));
  if (!unity) return no_memory();
  for (size_t j = 0; j < x.cols; ++j) unity[j] = 1;
  const datamunge_cvec_f64 multipliers = datamunge_cvec_f64_of(unity, x.cols);
  datamunge_stats_KnnSearch search;
  const datamunge_status status = datamunge_stats_knn_search_init(x.rows, &search);
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < x.rows; ++i) {
      const datamunge_stats_KnnRanked ranking = datamunge_stats_knn_search(&search, x,
          datamunge_stats_knn_row_view(x, i), metric, k, multipliers, i);
      memcpy(neighbors + i * k, ranking.rows, k * sizeof(size_t));
    }
  datamunge_stats_knn_search_clear(&search);
  datamunge_free(unity);
  return status;
}

/** @brief Finds a union-find root with path halving. */
static size_t find_root(size_t* parent, size_t vertex) {
  while (parent[vertex] != vertex) {
    parent[vertex] = parent[parent[vertex]];
    vertex = parent[vertex];
  }
  return vertex;
}

/** @brief Numbers components by first occurrence in fitted-row order. */
static datamunge_status components(datamunge_stats_LLEFit* fit) {
  const size_t n = fit->observations, k = fit->n_neighbors;
  size_t* parent = datamunge_alloc(n * sizeof(size_t));
  int* root_label = datamunge_alloc(n * sizeof(int));
  if (!parent || !root_label) {
    datamunge_free(parent);
    datamunge_free(root_label);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    parent[i] = i;
    root_label[i] = -1;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < k; ++a) {
      const size_t neighbor_root = find_root(parent, fit->neighbors[i * k + a]);
      parent[find_root(parent, i)] = neighbor_root;
    }
  int count = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t root = find_root(parent, i);
    if (root_label[root] < 0) root_label[root] = count++;
    fit->component_labels[i] = root_label[root];
  }
  fit->connected_components = (size_t)count;
  datamunge_free(root_label);
  datamunge_free(parent);
  return DATAMUNGE_OK;
}

/** @brief Computes every row's local fit and squared error in input space. */
static datamunge_status weight_rows(datamunge_cmat_f64 x, double regularization, datamunge_stats_LLEFit* fit) {
  const size_t k = fit->n_neighbors;
  datamunge_cvec_f64* neighbors = datamunge_alloc(k * sizeof(*neighbors));
  if (!neighbors) return no_memory();
  WeightWork work = {0};
  datamunge_status status = weight_work_init(&work, k);
  for (size_t i = 0; i < x.rows && status == DATAMUNGE_OK; ++i) {
    const datamunge_cvec_f64 point = datamunge_stats_knn_row_view(x, i);
    for (size_t a = 0; a < k; ++a)
      neighbors[a] = datamunge_stats_knn_row_view(x, fit->neighbors[i * k + a]);
    double* w = fit->weights + i * k;
    status = reconstruction(point, neighbors, regularization, datamunge_vec_f64_of(w, k), &work);
    if (status != DATAMUNGE_OK) break;
    double error = 0;
    for (size_t f = 0; f < x.cols; ++f) {
      double residual = datamunge_cvec_f64_get(point, f);
      for (size_t a = 0; a < k; ++a) residual -= w[a] * datamunge_cvec_f64_get(neighbors[a], f);
      error += residual * residual;
    }
    fit->reconstruction_errors[i] = error;
  }
  weight_work_clear(&work);
  datamunge_free(neighbors);
  return status;
}

/** @brief Assembles M = I - W - W-transpose + W-transpose W in input neighbour order. */
static void assemble_cost(const datamunge_stats_LLEFit* fit, double* matrix) {
  const size_t n = fit->observations, k = fit->n_neighbors;
  for (size_t i = 0; i < n; ++i) {
    matrix[i * n + i] += 1;
    const size_t* neighbors = fit->neighbors + i * k;
    const double* w = fit->weights + i * k;
    for (size_t a = 0; a < k; ++a) {
      matrix[i * n + neighbors[a]] -= w[a];
      matrix[neighbors[a] * n + i] -= w[a];
      for (size_t b = 0; b < k; ++b) matrix[neighbors[a] * n + neighbors[b]] += w[a] * w[b];
    }
  }
}

/** @brief Shifts the component indicators above a Gershgorin bound of the original spectrum. */
static datamunge_status shift_components(const datamunge_stats_LLEFit* fit, double* matrix) {
  const size_t n = fit->observations, count = fit->connected_components;
  if (n - count < fit->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LLE: too few observations for n_components after discarding trivial eigenvalues");
  double bound = 0;
  for (size_t i = 0; i < n; ++i) {
    double row_sum = 0;
    for (size_t j = 0; j < n; ++j) row_sum += fabs(matrix[i * n + j]);
    if (bound < row_sum) bound = row_sum;
  }
  const double shift = bound + 1.0;
  size_t* component_size = datamunge_calloc(count, sizeof(size_t));
  if (!component_size) return no_memory();
  for (size_t i = 0; i < n; ++i) ++component_size[fit->component_labels[i]];
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (fit->component_labels[i] == fit->component_labels[j])
        matrix[i * n + j] += shift / (double)component_size[fit->component_labels[i]];
  datamunge_free(component_size);
  return DATAMUNGE_OK;
}

/** @brief Computes and orients the embedding, and restores trivial zeros to the spectrum. */
static datamunge_status embed(datamunge_stats_LLEFit* fit) {
  const size_t n = fit->observations, d = fit->n_components, count = fit->connected_components;
  double* matrix = datamunge_calloc(n * n, sizeof(double));
  double* vectors = datamunge_alloc(n * n * sizeof(double));
  datamunge_status status;
  if (!matrix || !vectors) {
    status = no_memory();
    goto done;
  }
  assemble_cost(fit, matrix);
  status = shift_components(fit, matrix);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(matrix, n, n), fit->eigenvalues,
                                               datamunge_mat_f64_of(vectors, n, n));
  if (status != DATAMUNGE_OK) goto done;
  memmove(fit->eigenvalues, fit->eigenvalues + count, (n - count) * sizeof(double));
  for (size_t i = n - count; i < n; ++i) fit->eigenvalues[i] = 0;
  for (size_t c = 0; c < d; ++c) {
    const size_t col = n - 1 - c;
    size_t peak = 0;
    for (size_t i = 1; i < n; ++i)
      if (fabs(vectors[i * n + col]) > fabs(vectors[peak * n + col])) peak = i;
    const double sign = vectors[peak * n + col] < 0 ? -1.0 : 1.0;
    for (size_t i = 0; i < n; ++i) fit->embedding[i * d + c] = sign * vectors[i * n + col];
  }
done:
  datamunge_free(vectors);
  datamunge_free(matrix);
  return status;
}

datamunge_status datamunge_stats_fit_lle(const double* const* values, const uint8_t* const* valid, size_t features,
    size_t nrows, const datamunge_stats_LLEOptions* options, datamunge_stats_LLEFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: missing result");
  *out = (datamunge_stats_LLEFit){0};
  DATAMUNGE_TRY(datamunge_stats_lle_check(features, options));
  DATAMUNGE_TRY(check_features(values, features, nrows));
  const size_t k = options->n_neighbors, d = options->n_components;
  datamunge_stats_LLEFit fit = {.n_neighbors = k, .n_components = d};
  fit.kept_rows = datamunge_alloc(nrows * sizeof(size_t));
  if (!fit.kept_rows) return no_memory();
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    size_t j = 0;
    while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
    if (j == features) fit.kept_rows[n++] = i;
  }
  double* x = NULL;
  datamunge_status status;
  if (n <= k) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE: need at least n_neighbors + 1 complete observations");
    goto done;
  }
  if (n > INT_MAX || oversized(n, n) || oversized(n, features)) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLE: dense workspace exceeds storage capacity");
    goto done;
  }
  fit.observations = n;
  fit.neighbors = datamunge_alloc(n * k * sizeof(size_t));
  fit.weights = datamunge_alloc(n * k * sizeof(double));
  fit.reconstruction_errors = datamunge_alloc(n * sizeof(double));
  fit.component_labels = datamunge_alloc(n * sizeof(int));
  fit.eigenvalues = datamunge_alloc(n * sizeof(double));
  fit.embedding = datamunge_alloc(n * d * sizeof(double));
  x = datamunge_alloc(n * features * sizeof(double));
  if (!fit.neighbors || !fit.weights || !fit.reconstruction_errors || !fit.component_labels || !fit.eigenvalues ||
      !fit.embedding || !x) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < features; ++j) x[i * features + j] = values[j][fit.kept_rows[i]];
  const datamunge_cmat_f64 rows = datamunge_cmat_f64_of(x, n, features);
  status = nearest(rows, options->metric, k, fit.neighbors);
  if (status == DATAMUNGE_OK) status = components(&fit);
  if (status == DATAMUNGE_OK) status = weight_rows(rows, options->regularization, &fit);
  if (status == DATAMUNGE_OK) status = embed(&fit);
done:
  datamunge_free(x);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_LLEFit_clear(&fit);
  return status;
}

/** @brief Scratch limits for cost evaluation. */
enum {
  cost_batch_size = 128,  /**< Maximum number of graph rows borrowed per callback. */
  cost_stack_values = 256 /**< Maximum number of centred coordinates stored on the stack. */
};

/** @brief Validates the candidate, then centres it and computes its norm. */
static datamunge_status prepare_cost(size_t rows, datamunge_cvec_f64 values, double* out,
    double* stack, double** centered, double* norm) {
  if (values.size != rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE::cost: values must have one entry per fitted observation");
  if (!out || (rows && !values.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE::cost: missing value or graph buffers");
  if (rows > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLE::cost: workspace exceeds storage capacity");
  double sum = 0, sum2 = 0;
  for (size_t i = 0; i < rows; ++i) sum += datamunge_cvec_f64_get(values, i);
  const double mean = rows ? sum / (double)rows : 0;
  double* buffer = rows <= cost_stack_values ? stack : datamunge_alloc(rows * sizeof(double));
  if (!buffer) return no_memory();
  for (size_t i = 0; i < rows; ++i) {
    const double delta = datamunge_cvec_f64_get(values, i) - mean;
    buffer[i] = delta;
    sum2 += delta * delta;
  }
  if (!(sum2 > 0)) {
    if (buffer != stack) datamunge_free(buffer);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE::cost: values must not be constant");
  }
  *centered = buffer;
  *norm = sqrt(sum2);
  return DATAMUNGE_OK;
}

/** @brief Computes one row's squared residual, or a negative sentinel for an invalid graph row. */
static inline double cost_row(datamunge_cvec_sz indices, datamunge_cvec_f64 weights, const double* values,
    size_t rows, size_t i, double norm) {
  if (indices.size != weights.size || (weights.size && (!indices.data || !weights.data))) return -1;
  double residual = values[i];
  for (size_t a = 0; a < indices.size; ++a) {
    const size_t j = datamunge_cvec_sz_get(indices, a);
    if (j >= rows) return -2;
    residual -= datamunge_cvec_f64_get(weights, a) * values[j];
  }
  const double scaled = residual / norm;
  return scaled * scaled;
}

/** @brief Reports the graph-input error identified by a negative row contribution. */
static datamunge_status cost_error(double value) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, value == -1
      ? "LLE::cost: mismatched neighbors and weights" : "LLE::cost: neighbor index out of range");
}

datamunge_status datamunge_stats_lle_cost(const datamunge_cvec_sz* neighbors, const datamunge_cvec_f64* weights,
    size_t rows, datamunge_cvec_f64 values, double* out) {
  double stack[cost_stack_values], *centered, norm, total = 0;
  DATAMUNGE_TRY(prepare_cost(rows, values, out, stack, &centered, &norm));
  datamunge_status status = DATAMUNGE_OK;
  if (!neighbors || !weights) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE::cost: missing value or graph buffers");
  } else {
    for (size_t i = 0; i < rows; ++i) {
      const double value = cost_row(neighbors[i], weights[i], centered, rows, i, norm);
      if (value < 0) {
        status = cost_error(value);
        break;
      }
      total += value;
    }
  }
  if (centered != stack) datamunge_free(centered);
  if (status == DATAMUNGE_OK) *out = total;
  return status;
}

datamunge_status datamunge_stats_lle_cost_rows(datamunge_stats_LLECostRows read_rows, void* context,
    size_t rows, size_t n_neighbors, datamunge_cvec_f64 values, double* out) {
  if (!read_rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLE::cost: missing row reader");
  double stack[cost_stack_values], *centered, norm, total = 0;
  DATAMUNGE_TRY(prepare_cost(rows, values, out, stack, &centered, &norm));
  const size_t* neighbors[cost_batch_size];
  const double* weights[cost_batch_size];
  datamunge_status status = DATAMUNGE_OK;
  for (size_t first = 0; first < rows;) {
    const size_t count = rows - first < cost_batch_size ? rows - first : cost_batch_size;
    status = read_rows(context, first, count, neighbors, weights);
    if (status != DATAMUNGE_OK) break;
    for (size_t i = 0; i < count; ++i) {
      const double value = cost_row(datamunge_cvec_sz_of(neighbors[i], n_neighbors),
                                    datamunge_cvec_f64_of(weights[i], n_neighbors), centered, rows, first + i, norm);
      if (value < 0) {
        status = cost_error(value);
        break;
      }
      total += value;
    }
    if (status != DATAMUNGE_OK) break;
    first += count;
  }
  if (centered != stack) datamunge_free(centered);
  if (status == DATAMUNGE_OK) *out = total;
  return status;
}

datamunge_status datamunge_stats_lle_plot_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t dimension_x, size_t dimension_y, const datamunge_text* labels, size_t label_count) {
  return datamunge_stats_detail_embedding_scatter(plot, embedding, dimension_x, dimension_y, labels, label_count, true,
                                                    "Locally Linear Embedding", "LLE::plot_embedding");
}
