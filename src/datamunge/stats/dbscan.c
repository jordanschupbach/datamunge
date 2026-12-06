/** @file dbscan.c
 *  @brief Density clustering using packed neighbourhoods and a bounded expansion queue.
 */
#include <datamunge/stats/dbscan.h>

#include <datamunge/base/alloc.h>

#include "detail/density_kernels.h"

#include <limits.h>
#include <math.h>

/** @brief Internal labels and neighbourhood packing width. */
enum {
  DBSCAN_UNVISITED = -2, /**< Row has no assignment yet. */
  DBSCAN_NOISE = -1,     /**< Visited row that can still be claimed as a border point. */
  DBSCAN_WORD_BITS = 64  /**< Number of neighbours represented by one word. */
};

/** @brief Accumulates distance in feature order.
 *  @param points Row-by-feature view.
 *  @param i First row.
 *  @param j Second row.
 *  @param metric Selected distance.
 *  @return Distance between rows i and j. */
static double row_distance(datamunge_cmat_f64 points, size_t i, size_t j, datamunge_stats_DistanceMetric metric) {
  if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) return density_euclidean(points, i, j);
  const double* left = points.data + (ptrdiff_t)i * points.row_stride;
  const double* right = points.data + (ptrdiff_t)j * points.row_stride;
  double sum = 0.0;
  for (size_t col = 0; col < points.cols; ++col) {
    const ptrdiff_t offset = (ptrdiff_t)col * points.col_stride;
    sum += fabs(left[offset] - right[offset]);
  }
  return sum;
}

/** @brief Records the connection from a row to the given neighbour.
 *  @param row Packed neighbourhood to update.
 *  @param i Neighbour to record. */
static void set_neighbor(uint64_t* row, size_t i) {
  row[i / DBSCAN_WORD_BITS] |= UINT64_C(1) << (i % DBSCAN_WORD_BITS);
}

/** @brief Claims neighbours in row order and enqueues unvisited ones for expansion.
 *  @param row Packed neighbourhood to scan.
 *  @param n Number of input rows.
 *  @param cluster Cluster claiming its neighbours.
 *  @param labels Current row labels.
 *  @param queue Expansion queue with room for all rows.
 *  @param tail Current number of entries in the queue.
 *  @return Updated number of entries in the queue. */
static size_t expand(const uint64_t* row, size_t n, int cluster, int* labels, size_t* queue, size_t tail) {
  for (size_t i = 0; i < n; ++i) {
    const uint64_t mask = UINT64_C(1) << (i % DBSCAN_WORD_BITS);
    if (labels[i] >= 0 || !(row[i / DBSCAN_WORD_BITS] & mask)) continue;
    if (labels[i] == DBSCAN_UNVISITED) queue[tail++] = i;
    labels[i] = cluster;
  }
  return tail;
}

datamunge_status datamunge_stats_DBSCANOptions_validate(datamunge_stats_DBSCANOptions options) {
  if (options.eps <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DBSCAN: eps must be positive");
  if (options.min_samples == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DBSCAN: min_samples must be at least 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_dbscan(datamunge_cmat_f64 points, datamunge_stats_DBSCANOptions options,
    int* labels, size_t label_count, datamunge_stats_DBSCANFit* out) {
  datamunge_status status = datamunge_stats_DBSCANOptions_validate(options);
  if (status != DATAMUNGE_OK) return status;
  const size_t n = points.rows;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DBSCAN: no complete observations to fit");
  if (points.cols == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DBSCAN: feature_columns must not be empty");
  if (!points.data || !labels || label_count < n || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DBSCAN: missing input or output buffer");
  if (n > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DBSCAN: too many observations");

  if (options.min_samples > n) {
    for (size_t i = 0; i < n; ++i) labels[i] = DBSCAN_NOISE;
    *out = (datamunge_stats_DBSCANFit){0, n};
    return DATAMUNGE_OK;
  }

  const size_t words = (n - 1) / DBSCAN_WORD_BITS + 1;
  if (n > SIZE_MAX / sizeof(size_t) || n > SIZE_MAX / sizeof(uint64_t) / words)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DBSCAN: neighbourhood workspace is too large");

  uint64_t* neighbors = datamunge_calloc(n * words, sizeof *neighbors);
  size_t* degree = datamunge_alloc(n * sizeof *degree);
  size_t* queue = datamunge_alloc(n * sizeof *queue);
  if (!neighbors || !degree || !queue) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "DBSCAN: out of memory");
  } else {
    for (size_t i = 0; i < n; ++i) {
      labels[i] = DBSCAN_UNVISITED;
      degree[i] = 1;  /* A row counts itself without adding a self edge. */
    }
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) {
        if (row_distance(points, i, j, options.metric) <= options.eps) {
          set_neighbor(neighbors + i * words, j);
          set_neighbor(neighbors + j * words, i);
          ++degree[i];
          ++degree[j];
        }
      }
    }

    datamunge_stats_DBSCANFit fit = {0, 0};
    for (size_t i = 0; i < n; ++i) {
      if (labels[i] != DBSCAN_UNVISITED) continue;
      if (degree[i] < options.min_samples) {
        labels[i] = DBSCAN_NOISE;
        continue;
      }
      const int cluster = (int)fit.n_clusters++;
      labels[i] = cluster;
      size_t tail = expand(neighbors + i * words, n, cluster, labels, queue, 0);
      for (size_t head = 0; head < tail; ++head) {
        const size_t j = queue[head];
        if (degree[j] >= options.min_samples)
          tail = expand(neighbors + j * words, n, cluster, labels, queue, tail);
      }
    }
    for (size_t i = 0; i < n; ++i)
      if (labels[i] == DBSCAN_NOISE) ++fit.n_noise;
    *out = fit;
  }
  datamunge_free(queue);
  datamunge_free(degree);
  datamunge_free(neighbors);
  return status;
}
