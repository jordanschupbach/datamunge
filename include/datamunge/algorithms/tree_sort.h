/** @file tree_sort.h
 *  @brief Unbalanced binary-search-tree sort with node layout, depths and comparison counts.
 *
 *  C++: datamunge/algorithms/tree_sort.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TREE_SORT_H
#define DATAMUNGE_ALGORITHMS_TREE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tree layout and sorted keys; every array has @c size entries.
 *  Release with datamunge_algorithms_TreeSortWork_free(). */
typedef struct datamunge_algorithms_TreeSortWork {
  size_t size;        /**< Number of keys (and nodes). */
  int* values;        /**< Node keys in insertion order. */
  int* left;          /**< Left-child ids, -1 when absent. */
  int* right;         /**< Right-child ids, -1 when absent. */
  size_t* depth;      /**< Node depth, root 0. */
  size_t* inorder;    /**< Node ids in emission order. */
  int* sorted;        /**< Sorted keys (stable: equal keys keep input order). */
  size_t comparisons; /**< Key comparisons. */
} datamunge_algorithms_TreeSortWork;

/** @brief Sorts by inserting into an unbalanced BST (ties go right) and walking it in order.
 *  @param input Keys (may be NULL when @p n is 0).  @param n Key count, at most 1000000.
 *  @param max_comparisons Comparison cap (no zero-disables: a cap of 0 fails on the first comparison).
 *  @param out Receives the work; release with datamunge_algorithms_TreeSortWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("tree_sort: key limit",
 *          "tree_sort: comparison limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tree_sort_work(const int* input, size_t n, size_t max_comparisons,
                                                                     datamunge_algorithms_TreeSortWork* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_TreeSortWork_free(datamunge_algorithms_TreeSortWork* work);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TREE_SORT_H */
