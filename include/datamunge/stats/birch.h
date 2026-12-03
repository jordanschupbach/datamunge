/** @file birch.h
 *  @brief BIRCH (Zhang, Ramakrishnan and Livny 1996): a balanced cluster-feature tree built by
 *         streaming rows, and count-weighted Ward clustering of its leaf summaries.
 *
 *  Trees are persistent: nodes are shared, reference counted (atomically) and path-copied on
 *  insertion, so datamunge_stats_Birch_clone() is O(1) and a batch is committed as a whole.
 *  Features are accumulated in long double. C++: datamunge/stats/birch.hpp (Birch) wraps this API.
 */
#ifndef DATAMUNGE_STATS_BIRCH_H
#define DATAMUNGE_STATS_BIRCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque CF-tree snapshot. */
typedef struct datamunge_stats_Birch datamunge_stats_Birch;

/** @brief Tree controls (C++ BirchOptions). */
typedef struct datamunge_stats_BirchOptions {
  double threshold;        /**< Maximum RMS radius of an absorbing leaf feature. Default 0.5. */
  size_t branching_factor; /**< Maximum entries per node, at least two. Default 50. */
} datamunge_stats_BirchOptions;

/** @brief Library-allocated feature summaries (C++ std::vector<BirchFeature>). */
typedef struct datamunge_stats_BirchSummaries {
  size_t       size;       /**< Number of features. */
  size_t       dimensions; /**< Centroid width. */
  size_t*      counts;     /**< Observation count of each feature. */
  double*      centroids;  /**< size x dimensions row-major centroids. */
  long double* radii;      /**< RMS radius of each feature. */
} datamunge_stats_BirchSummaries;

/** @brief Structure of one tree entry (C++ BirchTreeEntry without its feature). */
typedef struct datamunge_stats_BirchTreeEntry {
  size_t depth;      /**< 0 for root entries. */
  size_t parent;     /**< Parent entry index, or SIZE_MAX for root entries. */
  int    leaf;       /**< Nonzero for a leaf subcluster. */
  size_t leaf_index; /**< Position among the leaf summaries, or SIZE_MAX. */
} datamunge_stats_BirchTreeEntry;

/** @brief Every tree entry in depth-first preorder: features plus structure. */
typedef struct datamunge_stats_BirchTreeEntries {
  datamunge_stats_BirchSummaries  features; /**< Feature of each entry. */
  datamunge_stats_BirchTreeEntry* entries;  /**< features.size structure records. */
} datamunge_stats_BirchTreeEntries;

/** @brief Ward partition of the leaf summaries (C++ BirchPartition). */
typedef struct datamunge_stats_BirchPartition {
  datamunge_stats_BirchSummaries leaves;      /**< Leaf summaries in traversal order. */
  size_t*                        leaf_labels; /**< leaves.size zero-based global labels. */
  datamunge_stats_BirchSummaries clusters;    /**< Merged summaries, numbered by first member leaf. */
} datamunge_stats_BirchPartition;

/** @brief The documented defaults of datamunge_stats_BirchOptions. */
DATAMUNGE_C_API datamunge_stats_BirchOptions datamunge_stats_BirchOptions_default(void);

/** @brief Creates an empty tree of @p dimensions features.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("BIRCH: invalid feature width, radius threshold
 *          or branching factor") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_create(size_t dimensions,
                                                              const datamunge_stats_BirchOptions* options,
                                                              datamunge_stats_Birch** out);

/** @brief Releases a tree (NULL is allowed); shared nodes survive in other snapshots. */
DATAMUNGE_C_API void datamunge_stats_Birch_free(datamunge_stats_Birch* birch);

/** @brief An independent snapshot sharing the current nodes.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_clone(const datamunge_stats_Birch* birch,
                                                             datamunge_stats_Birch** out);

/** @brief Adds rows in order; on any error the tree is unchanged.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("BIRCH: invalid input data shape or values"),
 *          DATAMUNGE_LENGTH_ERROR ("BIRCH: total observation count overflows") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_partial_fit(datamunge_stats_Birch* birch,
                                                                   datamunge_cmat_f64 observations);

/** @brief Number of streamed observations. */
DATAMUNGE_C_API size_t datamunge_stats_Birch_observations(const datamunge_stats_Birch* birch);

/** @brief Number of levels: 0 when empty, 1 for a single leaf node. */
DATAMUNGE_C_API size_t datamunge_stats_Birch_height(const datamunge_stats_Birch* birch);

/** @brief Leaf summaries in depth-first order.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_leaf_summaries(const datamunge_stats_Birch* birch,
                                                                      datamunge_stats_BirchSummaries* out);

/** @brief Every entry in depth-first preorder.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_tree_entries(const datamunge_stats_Birch* birch,
                                                                    datamunge_stats_BirchTreeEntries* out);

/** @brief Count-weighted Ward clustering of the leaf summaries into @p clusters groups.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("BIRCH: cluster count is outside the leaf
 *          count"), DATAMUNGE_LENGTH_ERROR ("BIRCH: Ward merge queue exceeds storage capacity") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_Birch_cluster_leaves(const datamunge_stats_Birch* birch,
                                                                      size_t clusters,
                                                                      datamunge_stats_BirchPartition* out);

/** @brief Label of the nearest leaf centroid for each observation row (out: rows labels).
 *  @param centroids Pointer to each leaf centroid.
 *  @param centroid_sizes Length of each centroid.
 *  @param leaf_count Number of leaves.
 *  @param leaf_labels Labels of the leaves.
 *  @param label_count Number of labels.
 *  @param cluster_count Number of clusters.
 *  @param observations Rows to label.
 *  @param out Receives one label per row.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("BIRCH: invalid input geometry or partition",
 *          "BIRCH: invalid partition centroid or label"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_birch_predict(const double* const* centroids,
                                                               const size_t* centroid_sizes, size_t leaf_count,
                                                               const size_t* leaf_labels, size_t label_count,
                                                               size_t cluster_count, datamunge_cmat_f64 observations,
                                                               size_t* out);

/** @brief Releases the arrays of @p s (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_BirchSummaries_free(datamunge_stats_BirchSummaries* s);
/** @brief Releases the arrays of @p e (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_BirchTreeEntries_free(datamunge_stats_BirchTreeEntries* e);
/** @brief Releases the arrays of @p p (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_BirchPartition_free(datamunge_stats_BirchPartition* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BIRCH_H */
