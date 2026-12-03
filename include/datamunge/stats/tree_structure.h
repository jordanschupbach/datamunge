/** @file tree_structure.h
 *  @brief A model-independent view of a fitted binary axis-aligned decision tree, shared by the
 *         tree models and the tree plots.
 *
 *  C++: datamunge/stats/tree_structure.hpp (BinaryTreeNode) holds the same fields; here the
 *  class counts are a borrowed or owned (pointer, length) pair, as documented by each producer.
 */
#ifndef DATAMUNGE_STATS_TREE_STRUCTURE_H
#define DATAMUNGE_STATS_TREE_STRUCTURE_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One node of a fitted binary tree whose internal nodes ask x_feature <= threshold.
 *  Node 0 is the root; rows satisfying the test go to `left`, the others to `right`. */
typedef struct datamunge_stats_BinaryTreeNode {
  int leaf;                  /**< Nonzero for a leaf. */
  size_t feature;            /**< Split predictor index (internal nodes). */
  double threshold;          /**< Split threshold (internal nodes). */
  size_t left;               /**< Left child index (internal nodes). */
  size_t right;              /**< Right child index (internal nodes). */
  size_t depth;              /**< Depth; the root has depth 0. */
  size_t samples;            /**< Training rows reaching the node. */
  double value;              /**< Mean response (regression) or class index (classification). */
  double impurity;           /**< Node impurity. */
  double* class_counts;      /**< Training rows per class (classification), or NULL. */
  size_t class_count;        /**< Number of classes (0 for regression). */
} datamunge_stats_BinaryTreeNode;

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TREE_STRUCTURE_H */
