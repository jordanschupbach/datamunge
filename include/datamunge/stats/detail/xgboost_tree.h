/** @file xgboost_tree.h
 *  @brief Regularized second-order (Newton boosting) regression tree fit to gradient/hessian
 *         pairs, with column subsampling, monotone and interaction constraints.
 *
 *  C++: datamunge/stats/detail/xgboost_tree.hpp (detail::XGBoostTree) wraps this API.
 */
#ifndef DATAMUNGE_STATS_DETAIL_XGBOOST_TREE_H
#define DATAMUNGE_STATS_DETAIL_XGBOOST_TREE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/tree_structure.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Tree options (C++ defaults: depth 6, lambda 1, alpha 0, gamma 0, min child weight 1,
 *  min samples leaf 1, colsample 1, seed 0, no constraints). */
typedef struct datamunge_stats_XGBoostTreeOptions {
  size_t max_depth;               /**< Maximum depth. */
  double lambda;                  /**< L2 regularization on leaf weights. */
  double alpha;                   /**< L1 regularization on leaf weights. */
  double gamma;                   /**< Minimum gain required to keep a split. */
  double min_child_weight;        /**< Minimum sum of hessian in a child. */
  size_t min_samples_leaf;        /**< Minimum rows in a child. */
  double colsample_bytree;        /**< Fraction of columns drawn once per tree (SplitMix64(seed)). */
  uint64_t seed;                  /**< Seed of the column draw. */
  const int* monotone;            /**< Per column +1/-1/0, or NULL. */
  size_t monotone_size;           /**< 0 (none) or the number of columns. */
  const size_t* interaction_columns;     /**< Columns of all groups, concatenated. */
  const size_t* interaction_group_sizes; /**< Size of each group. */
  size_t interaction_group_count;        /**< Number of groups (0: no constraint). */
} datamunge_stats_XGBoostTreeOptions;

/** @brief A fitted tree (opaque). */
typedef struct datamunge_stats_XGBoostTree datamunge_stats_XGBoostTree;

/** @brief Creates an empty (unfitted) tree.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_XGBoostTree_create(datamunge_stats_XGBoostTree** out);
/** @brief Copies @p tree.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_XGBoostTree_clone(const datamunge_stats_XGBoostTree* tree,
                                                                  datamunge_stats_XGBoostTree** out);
/** @brief Releases @p tree (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_XGBoostTree_free(datamunge_stats_XGBoostTree* tree);

/** @brief Grows the tree on @p X with per-row @p gradient and @p hessian (replacing any previous fit;
 *         on error the tree is left empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("XGBoostTree: gradient and hessian need one
 *          entry per row", "XGBoostTree: monotone constraints need one entry per column",
 *          "XGBoostTree: interaction group column out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_XGBoostTree_fit(datamunge_stats_XGBoostTree* tree,
                                                                datamunge_cmat_f64 X, const double* gradient,
                                                                size_t gradient_size, const double* hessian,
                                                                size_t hessian_size,
                                                                const datamunge_stats_XGBoostTreeOptions* options);

/** @brief Number of nodes (0 for an unfitted or NULL tree). */
DATAMUNGE_C_API size_t datamunge_stats_XGBoostTree_node_count(const datamunge_stats_XGBoostTree* tree);

/** @brief Leaf weight of each row of @p X into @p out (X.rows values).
 *  @return DATAMUNGE_OK; DATAMUNGE_LOGIC_ERROR ("XGBoostTree: predict before fit") for rows on an
 *          unfitted tree; DATAMUNGE_INVALID_ARGUMENT ("XGBoostTree: X has too few columns"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_XGBoostTree_predict(const datamunge_stats_XGBoostTree* tree,
                                                                    datamunge_cmat_f64 X, double* out);

/** @brief Per feature (p values into @p out): summed split gain (@p kind 0), number of splits
 *         (1) or summed cover (2) over internal nodes.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("XGBoostTree: p must exceed every split
 *          feature", "XGBoostTree: unknown feature statistic"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_XGBoostTree_feature_statistic(const datamunge_stats_XGBoostTree* tree,
                                                                              size_t p, int kind, double* out);

/** @brief The nodes as BinaryTreeNode values (node_count entries into @p out): value is the leaf
 *         weight (0 for internal nodes), impurity the split gain, class_counts NULL. */
DATAMUNGE_C_API void datamunge_stats_XGBoostTree_tree_nodes(const datamunge_stats_XGBoostTree* tree,
                                                           datamunge_stats_BinaryTreeNode* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_XGBOOST_TREE_H */
