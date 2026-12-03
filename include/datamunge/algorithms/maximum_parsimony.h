/** @file maximum_parsimony.h
 *  @brief Fitch small parsimony on a rooted full binary tree (states 0..31 as bit masks), with a
 *         minimum-change witness assignment, optional capture of every node and edge, multi-site
 *         scores, and four-taxon helpers.
 *
 *  C++: datamunge/algorithms/maximum_parsimony.hpp wraps this API (datamunge::algorithms::fitch_analyze,
 *  fitch_trace, fitch_small_parsimony, parsimony_site_scores, parsimony_score,
 *  parsimony_four_taxon_tree, parsimony_four_taxon_column, parsimony_demo_columns). State columns
 *  are node-indexed; internal-node entries are ignored.
 */
#ifndef DATAMUNGE_ALGORITHMS_MAXIMUM_PARSIMONY_H
#define DATAMUNGE_ALGORITHMS_MAXIMUM_PARSIMONY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Rooted tree (C++: ParsimonyTree). Release library-built trees with datamunge_algorithms_ParsimonyTree_free(). */
typedef struct datamunge_algorithms_ParsimonyTree {
  int root;          /**< Root id, -1 for an empty tree. */
  int* children;     /**< node_count (left, right) pairs; (-1, -1) marks a leaf. */
  size_t node_count; /**< Number of nodes. */
} datamunge_algorithms_ParsimonyTree;

/** @brief Work counters (C++: FitchWork). */
typedef struct datamunge_algorithms_FitchWork {
  size_t nodes;         /**< Postorder evaluations. */
  size_t leaves;        /**< Leaf reads. */
  size_t intersections; /**< Nonempty intersections. */
  size_t unions;        /**< Unions (each adds one to the score). */
  size_t edges;         /**< Witness child assignments. */
  size_t changes;       /**< Witness state changes. */
} datamunge_algorithms_FitchWork;

/** @brief Result. Release with datamunge_algorithms_FitchAnalysis_free(). */
typedef struct datamunge_algorithms_FitchAnalysis {
  int score;                           /**< Minimum number of changes. */
  uint32_t* masks;                     /**< Node-indexed feasible state masks (library-allocated). */
  int* states;                         /**< Node-indexed witness states (library-allocated). */
  size_t node_count;                   /**< Length of masks and states. */
  datamunge_algorithms_FitchWork work; /**< Work. */
} datamunge_algorithms_FitchAnalysis;

/** @brief One postorder node (C++: FitchStep). */
typedef struct datamunge_algorithms_FitchStep {
  int node;              /**< Node. */
  int left;              /**< Left child, -1 at a leaf. */
  int right;             /**< Right child, -1 at a leaf. */
  uint32_t left_mask;    /**< Left mask (0 at a leaf). */
  uint32_t right_mask;   /**< Right mask (0 at a leaf). */
  uint32_t intersection; /**< Intersection (0 at a leaf). */
  uint32_t mask;         /**< Mask written. */
  int before;            /**< Score before. */
  int after;             /**< Score after. */
} datamunge_algorithms_FitchStep;

/** @brief One witness edge (C++: FitchEdge). */
typedef struct datamunge_algorithms_FitchEdge {
  int parent;       /**< Parent. */
  int child;        /**< Child. */
  int parent_state; /**< Parent state. */
  int child_state;  /**< Child state. */
  bool changed;     /**< States differ. */
} datamunge_algorithms_FitchEdge;

/** @brief Complete record. Release with datamunge_algorithms_FitchTrace_free(). */
typedef struct datamunge_algorithms_FitchTrace {
  datamunge_algorithms_ParsimonyTree tree;     /**< Copy of the tree. */
  int* leaf_states;                            /**< Copy of the column (node_count values). */
  datamunge_algorithms_FitchAnalysis analysis; /**< Result. */
  datamunge_algorithms_FitchStep* steps;       /**< Postorder steps. */
  size_t step_count;                           /**< Number of steps. */
  datamunge_algorithms_FitchEdge* edges;       /**< Witness edges. */
  size_t edge_count;                           /**< Number of edges. */
  size_t captured_entries;                     /**< 7 n (1 when empty). */
} datamunge_algorithms_FitchTrace;

/** @brief Fitch scoring and witness for one column.
 *  @param tree The tree.
 *  @param states Node-indexed column.
 *  @param state_count Column length (must equal the node count).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (tree shape: "Fitch empty root", "Fitch root",
 *          "Fitch full binary children", "Fitch shared child", "Fitch parent count",
 *          "Fitch disconnected cycle"; column: "Fitch column length", "Fitch leaf state");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fitch_analyze(const datamunge_algorithms_ParsimonyTree* tree,
                                                                    const int* states, size_t state_count,
                                                                    datamunge_algorithms_FitchAnalysis* out);

/** @brief Fitch with capture.
 *  @param tree The tree.
 *  @param states Node-indexed column.
 *  @param state_count Column length.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("Fitch complete capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fitch_trace(const datamunge_algorithms_ParsimonyTree* tree,
                                                                  const int* states, size_t state_count,
                                                                  size_t max_entries,
                                                                  datamunge_algorithms_FitchTrace* out);

/** @brief Per-column scores (all columns are validated first).
 *  @param tree The tree.
 *  @param columns Column pointers.
 *  @param column_sizes Length of each column.
 *  @param column_count Number of columns.
 *  @param out Receives column_count scores (caller buffer).
 *  @return As analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parsimony_site_scores(
    const datamunge_algorithms_ParsimonyTree* tree, const int* const* columns, const size_t* column_sizes,
    size_t column_count, int* out);

/** @brief Sum of the per-column scores.
 *  @param tree The tree.
 *  @param columns Column pointers.
 *  @param column_sizes Length of each column.
 *  @param column_count Number of columns.
 *  @param out Receives the total.
 *  @return As site_scores(); DATAMUNGE_OVERFLOW ("Fitch summed score"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parsimony_score(const datamunge_algorithms_ParsimonyTree* tree,
                                                                      const int* const* columns,
                                                                      const size_t* column_sizes,
                                                                      size_t column_count, int* out);

/** @brief The tree ((a,b),(c,d)) on leaves 0..3 with internal nodes 4, 5 and root 6.
 *  @param a First leaf of the left pair.
 *  @param b Second leaf of the left pair.
 *  @param c First leaf of the right pair.
 *  @param d Second leaf of the right pair.
 *  @param out Receives the tree (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fitch four-taxon permutation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parsimony_four_taxon_tree(
    int a, int b, int c, int d, datamunge_algorithms_ParsimonyTree* out);

/** @brief Seven-node column with the four leaf states and -1 for internal nodes.
 *  @param states Leaf states (0..31).
 *  @param out Receives seven values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fitch four-taxon state"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parsimony_four_taxon_column(const int states[4], int out[7]);

/** @brief Five demonstration seven-node columns.
 *  @param count Receives 5.
 *  @return Static row-major 5 x 7 array. */
DATAMUNGE_C_API const int* datamunge_algorithms_parsimony_demo_columns(size_t* count);

/** @brief Releases members and zeroes (NULL ignored). @param p The tree. */
DATAMUNGE_C_API void datamunge_algorithms_ParsimonyTree_free(datamunge_algorithms_ParsimonyTree* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_FitchAnalysis_free(datamunge_algorithms_FitchAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FitchTrace_free(datamunge_algorithms_FitchTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MAXIMUM_PARSIMONY_H */
