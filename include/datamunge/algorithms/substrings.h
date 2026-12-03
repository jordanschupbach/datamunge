/** @file substrings.h
 *  @brief Ukkonen suffix-tree construction with work counters, pattern search, distinct-substring
 *         counting and a tree plot.
 *
 *  C++: datamunge/algorithms/substrings.hpp wraps this API (build_suffix_tree_work,
 *  build_suffix_tree, suffix_tree_contains, distinct_substring_count, suffix_tree_plot). Trees are
 *  stored flat: nodes plus a child pool sorted by key within each node (the C++ std::map order).
 *  Position n of the text is a virtual terminal with key 256.
 *
 *  Reference: E. Ukkonen (1995), On-line construction of suffix trees, Algorithmica 14(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_SUBSTRINGS_H
#define DATAMUNGE_ALGORITHMS_SUBSTRINGS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One node (C++ SuffixTreeNode with its children as a pool range). */
typedef struct datamunge_algorithms_SuffixTreeNode {
  int start;           /**< Edge start in the text (-1 for the root). */
  int end;             /**< Inclusive edge end; -1 for a leaf (runs to the terminal). */
  int suffix_link;     /**< Suffix link or -1. */
  size_t first_child;  /**< First entry in the child pool. */
  size_t nchildren;    /**< Number of children. */
} datamunge_algorithms_SuffixTreeNode;

/** @brief Borrowed flat suffix tree. */
typedef struct datamunge_algorithms_SuffixTree {
  const char* text;                                 /**< Text bytes. */
  size_t n;                                         /**< Text length. */
  const datamunge_algorithms_SuffixTreeNode* nodes; /**< Nodes, root first. */
  size_t nnodes;                                    /**< Node count. */
  const int* child_keys;                            /**< First-character keys (0..256), ascending per node. */
  const int* child_nodes;                           /**< Child node indices. */
} datamunge_algorithms_SuffixTree;

/** @brief A built tree with Ukkonen counters (C++ SuffixTreeWork). Release with
 *         datamunge_algorithms_SuffixTreeWork_free(). */
typedef struct datamunge_algorithms_SuffixTreeWork {
  datamunge_algorithms_SuffixTreeNode* nodes; /**< Nodes, root first. */
  size_t nnodes;                              /**< Node count. */
  int* child_keys;                            /**< Child pool keys. */
  int* child_nodes;                           /**< Child pool nodes. */
  size_t nchildren;                           /**< Child pool size. */
  size_t phases;                              /**< Phases, including the virtual terminal. */
  size_t extensions;                          /**< Active-point loop iterations. */
  size_t splits;                              /**< Edge splits. */
  size_t walk_downs;                          /**< Skip/count hops. */
  size_t* nodes_after_phase;                  /**< Node count at each phase end (phases entries). */
} datamunge_algorithms_SuffixTreeWork;

/** @brief Builds the suffix tree of @p text (n + 1 phases).
 *  @param out Receives the tree (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("suffix tree: text limit", n > 1000000);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_build_suffix_tree_work(const char* text, size_t n,
                                                                             datamunge_algorithms_SuffixTreeWork* out);

/** @brief Releases a tree and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SuffixTreeWork_free(datamunge_algorithms_SuffixTreeWork* w);

/** @brief Whether @p pattern labels a path from the root (empty patterns always match). */
DATAMUNGE_C_API int datamunge_algorithms_suffix_tree_contains(const datamunge_algorithms_SuffixTree* tree,
                                                              const char* pattern, size_t m);

/** @brief Total edge length minus leaf count over the non-root nodes. */
DATAMUNGE_C_API size_t datamunge_algorithms_distinct_substring_count(const datamunge_algorithms_SuffixTree* tree);

/** @brief Draws the tree: edges with their labels ($ marks the terminal), then the nodes.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_suffix_tree_plot(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_algorithms_SuffixTree* tree);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUBSTRINGS_H */
