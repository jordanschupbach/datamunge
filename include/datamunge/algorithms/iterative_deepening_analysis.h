/** @file iterative_deepening_analysis.h
 *  @brief Complete-tree controls and actual-pass diagrams for iterative deepening. */
#ifndef DATAMUNGE_ALGORITHMS_ITERATIVE_DEEPENING_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_ITERATIVE_DEEPENING_ANALYSIS_H

#include <datamunge/algorithms/iterative_deepening.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Owned b-ary tree with breadth-first indices and a last-leaf goal. */
typedef struct datamunge_algorithms_DeepeningTree {
  size_t  n;     /**< Complete vertex count. */
  size_t* edges; /**< Interleaved directed pairs, 2*(n-1) entries. */
  size_t  goal;  /**< Rightmost last leaf. */
  size_t  depth; /**< Requested complete edge depth. */
} datamunge_algorithms_DeepeningTree;

/** @brief Construct the entire requested tree after admitting its complete geometry.
 *  @param branching Positive number of children per internal node.
 *  @param depth Complete edge depth.
 *  @param max_vertices Vertex limit, or zero to disable.
 *  @param out Receives an owned tree, released with datamunge_algorithms_DeepeningTree_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deepening_tree(
    size_t                              branching,
    size_t                              depth,
    size_t                              max_vertices,
    datamunge_algorithms_DeepeningTree* out);

/** @brief Release the edges and clear the result.
 *  @param tree Owned tree or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_DeepeningTree_free(
    datamunge_algorithms_DeepeningTree* tree);

/** @brief Build a diagram of the supplied actual pass summaries in chronological order.
 *  @param passes Borrowed summaries, starting at depth zero.
 *  @param count Number of summaries, at least one.
 *  @param expanded Actual total prefix entries.
 *  @param found Whether the run found its goal.
 *  @param path_count Number of vertices on the final path.
 *  @param max_passes Complete display limit, or zero to disable.
 *  @param out Receives the owned diagram on success, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deepening_pass_diagram(
    const datamunge_algorithms_DeepeningPass* passes,
    size_t                                    count,
    size_t                                    expanded,
    bool                                      found,
    size_t                                    path_count,
    size_t                                    max_passes,
    datamunge_plot_Diagram**                  out);

DATAMUNGE_C_END
#endif
