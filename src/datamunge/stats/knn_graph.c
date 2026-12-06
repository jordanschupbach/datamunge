/** @file knn_graph.c
 *  @brief Symmetric nearest-neighbour graphs and random walks. */

#include <datamunge/stats/knn_graph.h>

#include <datamunge/base/alloc.h>
#include <datamunge/nn/blas.h>
#include <datamunge/nn/linalg_householder.h>

#include "../nn/blas_dispatch.h"
#include "../nn/linalg_dispatch.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief A candidate ranked by squared distance and then row index. */
typedef struct Neighbor {
  double distance; /**< Squared distance; infinity for the source vertex. */
  size_t row;      /**< Index of the candidate vertex. */
} Neighbor;

/** @brief Failure to allocate graph storage or workspace. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "KnnGraph: out of memory");
}

/** @brief Allocates an array after checking the byte count. */
static void* allocate(size_t count, size_t size) {
  return count > SIZE_MAX / size ? NULL : datamunge_alloc(count * size);
}

/** @brief Ranks a candidate before another, with NaNs after ordered distances. */
static bool nearer(Neighbor a, Neighbor b) {
  if (a.distance < b.distance) return true;
  if (b.distance < a.distance) return false;
  const bool a_nan = isnan(a.distance), b_nan = isnan(b.distance);
  return a_nan != b_nan ? !a_nan : a.row < b.row;
}

/** @brief Squared Euclidean distance in coordinate order. */
static double squared_distance(datamunge_cvec_f64 a, datamunge_cvec_f64 b) {
  double result = 0;
  for (size_t i = 0; i < a.size; ++i) {
    const double delta = datamunge_cvec_f64_get(a, i) - datamunge_cvec_f64_get(b, i);
    result += delta * delta;
  }
  return result;
}

/** @brief Moves a candidate down a max-heap until the farthest candidate is at its root. */
static void sift_down(Neighbor* heap, size_t position, size_t count, Neighbor candidate) {
  while (position < count / 2) {
    size_t child = 2 * position + 1;
    if (child + 1 < count && nearer(heap[child], heap[child + 1])) ++child;
    if (!nearer(candidate, heap[child])) break;
    heap[position] = heap[child];
    position = child;
  }
  heap[position] = candidate;
}

/** @brief Selects the k nearest candidates with bounded workspace. */
static void select_neighbors(const datamunge_cvec_f64* points, size_t count, size_t k, size_t row, Neighbor* heap) {
  const datamunge_cvec_f64 point = points[row];
  for (size_t i = 0; i < k; ++i)
    heap[i] = (Neighbor){i == row ? INFINITY : squared_distance(point, points[i]), i};
  for (size_t i = k / 2; i > 0; --i)
    sift_down(heap, i - 1, k, heap[i - 1]);
  for (size_t i = k; i < count; ++i) {
    const Neighbor candidate = {i == row ? INFINITY : squared_distance(point, points[i]), i};
    if (nearer(candidate, heap[0])) sift_down(heap, 0, k, candidate);
  }
}

/** @brief Compares vertex indices in ascending order. */
static int compare_rows(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/** @brief Sorts adjacency lists and compacts duplicate edges in place. */
static void compact_rows(datamunge_stats_KnnGraph* graph) {
  size_t written = 0;
  for (size_t i = 0; i < graph->size; ++i) {
    const size_t first = graph->row_start[i], last = graph->row_start[i + 1];
    size_t* row = graph->neighbors + first;
    qsort(row, last - first, sizeof(*row), compare_rows);
    graph->row_start[i] = written;
    for (size_t j = first; j < last; ++j) {
      const size_t neighbor = graph->neighbors[j];
      if (written == graph->row_start[i] || neighbor != graph->neighbors[written - 1])
        graph->neighbors[written++] = neighbor;
    }
    graph->degree[i] = (double)(written - graph->row_start[i]);
  }
  graph->row_start[graph->size] = written;
}

datamunge_status datamunge_stats_KnnGraph_build(const datamunge_cvec_f64* points,
    size_t count, size_t k, datamunge_stats_KnnGraph* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: missing output");
  *out = (datamunge_stats_KnnGraph){0};
  if (count < 2 || !k || k >= count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: need 1 <= k < number of points");
  if (!points) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: missing points");
  if (count == SIZE_MAX || count > SIZE_MAX / 2 / k) return no_memory();
  const size_t dimension = points[0].size;
  for (size_t i = 0; i < count; ++i) {
    if (points[i].size != dimension)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: all points must have the same dimension");
    if (dimension && !points[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: missing point coordinates");
  }

  Neighbor* heap = allocate(k, sizeof(*heap));
  size_t* directed = allocate(count * k, sizeof(*directed));
  size_t* cursor = datamunge_calloc(count, sizeof(*cursor));
  datamunge_stats_KnnGraph graph = {
    count, allocate(count + 1, sizeof(size_t)), allocate(2 * count * k, sizeof(size_t)), allocate(count, sizeof(double))
  };
  datamunge_status status = DATAMUNGE_OK;
  if (!heap || !directed || !cursor || !graph.row_start || !graph.neighbors || !graph.degree) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < count; ++i) {
    select_neighbors(points, count, k, i, heap);
    for (size_t j = 0; j < k; ++j) {
      const size_t neighbor = heap[j].row;
      directed[i * k + j] = neighbor;
      ++cursor[neighbor];
    }
  }
  graph.row_start[0] = 0;
  for (size_t i = 0; i < count; ++i) {
    graph.row_start[i + 1] = graph.row_start[i] + k + cursor[i];
    cursor[i] = graph.row_start[i];
  }
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j < k; ++j) {
      const size_t neighbor = directed[i * k + j];
      graph.neighbors[cursor[i]++] = neighbor;
      graph.neighbors[cursor[neighbor]++] = i;
    }
  compact_rows(&graph);
  *out = graph;
done:
  datamunge_free(heap);
  datamunge_free(directed);
  datamunge_free(cursor);
  if (status != DATAMUNGE_OK) datamunge_stats_KnnGraph_clear(&graph);
  return status;
}

void datamunge_stats_KnnGraph_clear(datamunge_stats_KnnGraph* graph) {
  if (!graph) return;
  datamunge_free(graph->row_start);
  datamunge_free(graph->neighbors);
  datamunge_free(graph->degree);
  *graph = (datamunge_stats_KnnGraph){0};
}

datamunge_status datamunge_stats_KnnGraph_neighbors(const datamunge_stats_KnnGraph* graph,
    size_t vertex, datamunge_cvec_sz* out) {
  if (!graph || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: missing graph or output");
  if (vertex >= graph->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "KnnGraph: vertex out of range");
  const size_t first = graph->row_start[vertex], last = graph->row_start[vertex + 1];
  *out = datamunge_cvec_sz_of(graph->neighbors + first, last - first);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KnnGraph_components(const datamunge_stats_KnnGraph* graph, size_t* out) {
  if (!graph || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: missing graph or output");
  *out = 0;
  const size_t n = graph->size;
  if (!n) return DATAMUNGE_OK;
  bool* seen = datamunge_calloc(n, sizeof(*seen));
  size_t* stack = allocate(n, sizeof(*stack));
  if (!seen || !stack) {
    datamunge_free(seen);
    datamunge_free(stack);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    if (seen[i]) continue;
    ++*out;
    seen[i] = true;
    size_t pending = 0;
    stack[pending++] = i;
    while (pending) {
      const size_t vertex = stack[--pending];
      for (size_t j = graph->row_start[vertex]; j < graph->row_start[vertex + 1]; ++j) {
        const size_t neighbor = graph->neighbors[j];
        if (!seen[neighbor]) {
          seen[neighbor] = true;
          stack[pending++] = neighbor;
        }
      }
    }
  }
  datamunge_free(seen);
  datamunge_free(stack);
  return DATAMUNGE_OK;
}

/** @brief Applies the adjacency matrix, optionally dividing by the degree at each vertex. */
static datamunge_status apply(const datamunge_stats_KnnGraph* graph, datamunge_cvec_f64 input,
    datamunge_vec_f64 output, bool normalize) {
  if (!graph || input.size != graph->size || output.size != graph->size ||
      (graph->size && (!input.data || !output.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: vector length must equal the number of vertices");
  for (size_t i = 0; i < graph->size; ++i) {
    double sum = 0;
    for (size_t j = graph->row_start[i]; j < graph->row_start[i + 1]; ++j)
      sum += datamunge_cvec_f64_get(input, graph->neighbors[j]);
    *datamunge_vec_f64_at(output, i) = normalize ? sum / graph->degree[i] : sum;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KnnGraph_adjacency_apply(const datamunge_stats_KnnGraph* graph,
    datamunge_cvec_f64 input, datamunge_vec_f64 output) {
  return apply(graph, input, output, false);
}

datamunge_status datamunge_stats_KnnGraph_random_walk_apply(const datamunge_stats_KnnGraph* graph,
    datamunge_cvec_f64 input, datamunge_vec_f64 output) {
  return apply(graph, input, output, true);
}

/** @brief Uses the selected BLAS dot reduction for the spectral Householder steps. */
static datamunge_status spectral_dot(int64_t n, const double* x, int64_t sx, const double* y, int64_t sy, double* out) {
  return datamunge_nn_ddot(n, x, sx, y, sy, out, NULL);
}

/** @brief Scales a strided Householder vector with the selected BLAS kernels. */
static datamunge_status spectral_scale(int64_t n, double alpha, double* x, int64_t stride) {
  return datamunge_nn_dscal(n, alpha, x, stride, NULL);
}

/** @brief Multiplies column-major blocks by applying the transposed row-major operation. */
static datamunge_status spectral_gemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double* a, int64_t lda, const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
  return datamunge_nn_dgemm(tb, ta, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, NULL);
}

/** @brief Applies a column-major Householder panel with the selected row-major GEMV kernel. */
static datamunge_status spectral_gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a, int64_t lda,
    const double* x, int64_t sx, double beta, double* y, int64_t sy) {
  return datamunge_nn_dgemv(!trans, n, m, alpha, a, lda, x, sx, beta, y, sy, NULL);
}

/** @brief Uses the native counterparts of the tensor eigensolver's selected kernels. */
static datamunge_status spectral_householder(const double* a, double* e, double* v, int64_t n) {
  const datamunge_nn_BlasKernels* blas = datamunge_nn_blas_kernels();
  const datamunge_nn_HouseholderOpsF64 kernels = {
    spectral_dot, spectral_scale, blas->daxpy, spectral_gemm, spectral_gemv, datamunge_nn_transpose_into_f64
  };
  const datamunge_nn_TridiagonalOpsF64 ops = {.householder = &kernels, .gemv_pair = blas->dgemv_pair};
  return datamunge_nn_eigh_householder_f64(a, e, v, n, 1, &ops);
}

datamunge_status datamunge_stats_KnnGraph_random_walk_spectrum(const datamunge_stats_KnnGraph* graph,
    datamunge_vec_f64 output) {
  if (!graph || output.size != graph->size || (graph->size && !output.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KnnGraph: vector length must equal the number of vertices");
  const size_t n = graph->size;
  if (!n) return DATAMUNGE_OK;
  if (n > INT64_MAX || n > SIZE_MAX / n) return no_memory();
  double* matrix = datamunge_calloc(n * n, sizeof(*matrix));
  double* values = allocate(n, sizeof(*values));
  if (!matrix || !values) {
    datamunge_free(matrix);
    datamunge_free(values);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t e = graph->row_start[i]; e < graph->row_start[i + 1]; ++e) {
      const size_t j = graph->neighbors[e];
      matrix[i * n + j] = 1 / sqrt(graph->degree[i] * graph->degree[j]);
    }
  const datamunge_nn_LinalgOps kernels = {.eigh = spectral_householder};
  const datamunge_status status = datamunge_nn_eigh_dispatch(matrix, values, NULL, (int64_t)n, &kernels);
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < n; ++i) *datamunge_vec_f64_at(output, i) = values[n - 1 - i];
  datamunge_free(matrix);
  datamunge_free(values);
  return status;
}
