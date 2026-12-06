/** @file knn_search.h
 *  @brief Private reusable work array for the exact, stable k-NN search.
 */
#ifndef DATAMUNGE_STATS_DETAIL_KNN_SEARCH_H
#define DATAMUNGE_STATS_DETAIL_KNN_SEARCH_H

#include <datamunge/stats/detail/knn_common.h>

/** @brief Owned scratch storage of one search, sized to its training matrix. */
typedef struct datamunge_stats_KnnSearch {
  double* distance; /**< Distances indexed by training row. */
  size_t* order;    /**< Two adjacent buffers for merge sorting training-row IDs. */
  size_t rows;      /**< Training rows supported by each buffer. */
} datamunge_stats_KnnSearch;

/** @brief Borrowed view of search results, valid until the next use of the workspace. */
typedef struct datamunge_stats_KnnRanked {
  const double* distance; /**< Distances indexed by training row. */
  const size_t* rows;     /**< The winning row IDs, nearest first. */
  size_t count;           /**< Number of winners. */
} datamunge_stats_KnnRanked;

/** @brief Allocates distances and sorting space for @p n training rows. */
datamunge_status datamunge_stats_knn_search_init(size_t n, datamunge_stats_KnnSearch* search);

/** @brief Frees a search workspace. */
void datamunge_stats_knn_search_clear(datamunge_stats_KnnSearch* search);

/** @brief Finds the first k rows under the existing k-NN distance and tie-ordering rules.
 *  @param search Workspace initialized for X.rows.
 *  @param X Training matrix.
 *  @param query Raw coordinates, one per training feature.
 *  @param metric Distance metric.
 *  @param k Requested number of neighbours.
 *  @param mult Per-feature distance multipliers.
 *  @param exclude Training row to skip, or SIZE_MAX.
 *  @return Borrowed nearest rows and their distances.
 */
datamunge_stats_KnnRanked datamunge_stats_knn_search(datamunge_stats_KnnSearch* search, datamunge_cmat_f64 X,
    datamunge_cvec_f64 query, datamunge_stats_DistanceMetric metric, size_t k, datamunge_cvec_f64 mult, size_t exclude);

/** @brief Borrows the features of a matrix row without copying.
 *  @param matrix Training or query points.
 *  @param row Input row index.
 *  @return Read-only feature view, with the matrix's column stride.
 */
static inline datamunge_cvec_f64 datamunge_stats_knn_row_view(datamunge_cmat_f64 matrix, size_t row) {
  return (datamunge_cvec_f64){matrix.cols ? matrix.data + (ptrdiff_t)row * matrix.row_stride : NULL,
      matrix.cols, matrix.col_stride};
}

/** @brief Writes one neighbour list per query with a reusable search workspace.
 *  @param X Validated training matrix.
 *  @param query Validated query matrix with the same feature count.
 *  @param metric Distance metric.
 *  @param k Requested number of neighbours.
 *  @param multipliers Per-feature distance multipliers.
 *  @param out Output buffers, each with room for min(k, X.rows) neighbours.
 *  @param output_count Number of supplied output buffers.
 *  @param who Public caller name for errors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
datamunge_status datamunge_stats_knn_neighbors(datamunge_cmat_f64 X, datamunge_cmat_f64 query,
    datamunge_stats_DistanceMetric metric, size_t k, datamunge_cvec_f64 multipliers,
    const datamunge_stats_KNNNeighborOutput* out, size_t output_count, const char* who);

#endif /* DATAMUNGE_STATS_DETAIL_KNN_SEARCH_H */
