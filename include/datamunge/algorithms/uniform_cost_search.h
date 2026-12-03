/** @file uniform_cost_search.h
 *  @brief Goal-directed uniform cost search (Dijkstra with early exit) with settlement histories.
 *
 *  C++: datamunge/algorithms/uniform_cost_search.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_UNIFORM_COST_SEARCH_H
#define DATAMUNGE_ALGORITHMS_UNIFORM_COST_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One weighted out-edge. */
typedef struct datamunge_algorithms_UniformCostEdge {
  int to;        /**< Target vertex. */
  double weight; /**< Finite nonnegative weight. */
} datamunge_algorithms_UniformCostEdge;

/** @brief One undirected edge of the example graph. */
typedef struct datamunge_algorithms_UniformCostExampleEdge {
  int u;         /**< First endpoint. */
  int v;         /**< Second endpoint. */
  double weight; /**< Weight. */
} datamunge_algorithms_UniformCostExampleEdge;

/** @brief Search result. Release with datamunge_algorithms_UniformCostResult_free(). */
typedef struct datamunge_algorithms_UniformCostResult {
  double cost;           /**< Goal distance when found, else 0. */
  int* path;             /**< Start-to-goal path when found, else NULL. */
  size_t path_size;      /**< Path length. */
  int found;             /**< Nonzero when the goal was settled. */
  int expanded;          /**< First-time settlements, including the goal. */
  int* settled;          /**< Settlement order. */
  double* settled_costs; /**< Distances aligned to settled. */
  size_t settled_size;   /**< Number of settlements. */
  size_t edge_checks;    /**< Outgoing relaxation checks. */
  size_t relaxations;    /**< Successful distance decreases. */
} datamunge_algorithms_UniformCostResult;

/** @brief Least-cost path from @p start to @p goal; equal distances settle the smaller vertex first.
 *
 *  The adjacency is CSR: row u holds edges[offsets[u] .. offsets[u + 1]).
 *  @param n Vertex count.  @param rows Number of adjacency rows (must equal n).
 *  @param offsets rows + 1 nondecreasing offsets (offsets[0] = 0).
 *  @param edges Out-edges.  @param start Start vertex.  @param goal Goal vertex.
 *  @param out Receives the result; release with datamunge_algorithms_UniformCostResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UCS shape/endpoints", "UCS edge");
 *          DATAMUNGE_LENGTH_ERROR ("UCS vertices", "UCS edges"); DATAMUNGE_OVERFLOW
 *          ("UCS cost overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_cost_search(
    int n, size_t rows, const size_t* offsets, const datamunge_algorithms_UniformCostEdge* edges, int start, int goal,
    datamunge_algorithms_UniformCostResult* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_UniformCostResult_free(datamunge_algorithms_UniformCostResult* result);

/** @brief The original undirected ten-vertex example (12 edges).
 *  @param count Receives 12 (may be NULL).
 *  @return Static edge array. */
DATAMUNGE_C_API const datamunge_algorithms_UniformCostExampleEdge* datamunge_algorithms_uniform_cost_example_edges(
    size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UNIFORM_COST_SEARCH_H */
