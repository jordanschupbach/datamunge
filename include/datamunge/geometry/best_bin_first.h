/** @file best_bin_first.h
 *  @brief Best Bin First (Beis and Lowe 1997) budgeted nearest-neighbour search in k-d trees.
 *
 *  BestBinFirst is the planar tree (one point per node, alternating axes, median splits);
 *  BestBinFirstKd is a bucketed tree in any dimension (median split of the widest coordinate)
 *  searched for k neighbours with a hyperplane or incremental cell (Arya and Mount) queue key.
 *  Medians are chosen with a stable sort of the node's range, so points with equal split
 *  coordinates are placed by their previous order.
 *
 *  C++: datamunge/geometry/best_bin_first.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_BEST_BIN_FIRST_H
#define DATAMUNGE_GEOMETRY_BEST_BIN_FIRST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque planar tree. Release with datamunge_geometry_BestBinFirst_free(). */
typedef struct datamunge_geometry_BestBinFirst datamunge_geometry_BestBinFirst;

/** @brief Opaque bucketed k-d tree. Release with datamunge_geometry_BestBinFirstKd_free(). */
typedef struct datamunge_geometry_BestBinFirstKd datamunge_geometry_BestBinFirstKd;

/** @brief Queue key of a BestBinFirstKd search. */
typedef enum datamunge_geometry_BinPriority {
  DATAMUNGE_GEOMETRY_BIN_PRIORITY_HYPERPLANE = 0, /**< Squared distance to the splitting hyperplane. */
  DATAMUNGE_GEOMETRY_BIN_PRIORITY_CELL = 1        /**< Squared distance to the whole cell. */
} datamunge_geometry_BinPriority;

/** @brief k-nearest result. Release with datamunge_geometry_BestBinFirstResult_free(). */
typedef struct datamunge_geometry_BestBinFirstResult {
  int* indices;      /**< Neighbour indices, nearest first. */
  double* distances; /**< Their Euclidean distances. */
  size_t count;      /**< Number of neighbours. */
  int examined;      /**< Distance computations. */
  int leaves;        /**< Leaf buckets visited. */
  bool exact;        /**< Ended by pruning rather than the budget. */
} datamunge_geometry_BestBinFirstResult;

/** @brief Builds a planar tree over @p points (copied).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_BestBinFirst_create(const datamunge_geometry_Point2D* points,
                                                                        size_t n,
                                                                        datamunge_geometry_BestBinFirst** out);

/** @brief Releases @p tree (NULL allowed). */
DATAMUNGE_C_API void datamunge_geometry_BestBinFirst_free(datamunge_geometry_BestBinFirst* tree);

/** @brief (Approximate) nearest point, examining at most @p max_search points (at least one).
 *  @param index Receives the point index, or -1 for an empty tree.  @param examined Receives the work. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_BestBinFirst_nearest_counted(
    const datamunge_geometry_BestBinFirst* tree, datamunge_geometry_Point2D query, int max_search, int* index,
    int* examined);

/** @brief Builds a bucketed tree over the rows (copied).
 *  @param rows Row pointers (n entries).  @param sizes Row lengths.  @param leaf_size Bucket size (>= 1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BestBinFirstKd: leaf_size must be at least 1",
 *          "BestBinFirstKd: all points must have the same dimension"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_BestBinFirstKd_create(const double* const* rows,
                                                                          const size_t* sizes, size_t n,
                                                                          int leaf_size,
                                                                          datamunge_geometry_BinPriority priority,
                                                                          datamunge_geometry_BestBinFirstKd** out);

/** @brief Releases @p tree (NULL allowed). */
DATAMUNGE_C_API void datamunge_geometry_BestBinFirstKd_free(datamunge_geometry_BestBinFirstKd* tree);

/** @brief Point dimension (0 for an empty tree). */
DATAMUNGE_C_API size_t datamunge_geometry_BestBinFirstKd_dimension(const datamunge_geometry_BestBinFirstKd* tree);

/** @brief Number of leaf buckets. */
DATAMUNGE_C_API size_t datamunge_geometry_BestBinFirstKd_leaf_count(const datamunge_geometry_BestBinFirstKd* tree);

/** @brief The @p k (approximate) nearest neighbours of @p query.
 *  @param max_examined Distance-computation budget; 0 or negative means unbounded.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BestBinFirstKd::knn: k must be at least 1",
 *          "BestBinFirstKd::knn: the query has the wrong dimension"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_BestBinFirstKd_knn(const datamunge_geometry_BestBinFirstKd* tree,
                                                                       const double* query, size_t query_dim, int k,
                                                                       int max_examined,
                                                                       datamunge_geometry_BestBinFirstResult* out);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_BestBinFirstResult_free(datamunge_geometry_BestBinFirstResult* result);

/** @brief Indices of the min(max(k, 0), n) points nearest to @p query by (squared distance, index).
 *  Every row must have at least @p query_dim entries.
 *  @param out Receives the indices (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_knn_brute_force(const double* const* rows, size_t n,
                                                                    const double* query, size_t query_dim, int k,
                                                                    int** out, size_t* count);

/** @brief For each point, its k nearest other points (brute force over k + 1 candidates).
 *  @param out Receives n * k indices, row-major (release with datamunge_free()).
 *  @param counts Receives each row's length (n entries; release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knn_lists: k must be at least 1 and below the
 *          number of points"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_knn_lists(const double* const* rows, const size_t* sizes,
                                                              size_t n, int k, int** out, size_t** counts);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_BEST_BIN_FIRST_H */
