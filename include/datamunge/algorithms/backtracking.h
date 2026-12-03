/** @file backtracking.h
 *  @brief Backtracking on graphs: simple-path counting, Hamiltonian-path search (index or
 *         Warnsdorff ordering, connectivity pruning) and grid/knight/complete graph generators.
 *
 *  Edge lists are interleaved vertex pairs: edges[2k], edges[2k+1] is edge k.
 *
 *  C++: datamunge/algorithms/backtracking.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_BACKTRACKING_H
#define DATAMUNGE_ALGORITHMS_BACKTRACKING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Totals from exhausting the backtracking tree of simple paths. */
typedef struct datamunge_algorithms_SimplePathCount {
  uint64_t paths;     /**< Simple paths from start to goal. */
  uint64_t nodes;     /**< Search-tree nodes. */
  uint64_t dead_ends; /**< Non-goal nodes with no unvisited neighbour. */
  size_t max_depth;   /**< Most edges on any explored path. */
} datamunge_algorithms_SimplePathCount;

/** @brief Neighbour order for the Hamiltonian search. */
typedef enum datamunge_algorithms_BranchOrder {
  DATAMUNGE_ALGORITHMS_BRANCH_ORDER_INDEX = 0,        /**< Ascending vertex index. */
  DATAMUNGE_ALGORITHMS_BRANCH_ORDER_FEWEST_ONWARD = 1 /**< Fewest unvisited neighbours first, ties by index. */
} datamunge_algorithms_BranchOrder;

/** @brief Result of a Hamiltonian-path search. Release with datamunge_algorithms_HamiltonianSearch_free(). */
typedef struct datamunge_algorithms_HamiltonianSearch {
  bool found;          /**< Whether a path through every vertex was found. */
  bool hit_limit;      /**< Whether the node limit stopped the search. */
  size_t* path;        /**< The path when found (else NULL). */
  size_t path_size;    /**< Its length. */
  uint64_t nodes;      /**< Search-tree nodes visited. */
  uint64_t backtracks; /**< Times a vertex was removed from the path. */
  uint64_t pruned;     /**< Subtrees cut by the connectivity test. */
} datamunge_algorithms_HamiltonianSearch;

/** @brief Edges of the rows x cols 4-neighbour grid; vertex (r, c) is r * cols + c.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param edges Receives interleaved pairs (datamunge_alloc; release with datamunge_free()).
 *  @param count Receives the number of edges.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grid_graph_edges(size_t rows, size_t cols, size_t** edges,
                                                                       size_t* count);

/** @brief Edges of the knight's-move graph on a rows x cols board.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param edges Receives interleaved pairs (datamunge_alloc).
 *  @param count Receives the number of edges.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knight_graph_edges(size_t rows, size_t cols, size_t** edges,
                                                                         size_t* count);

/** @brief Edges of the complete graph on @p n vertices.
 *  @param n Vertices.
 *  @param edges Receives interleaved pairs (datamunge_alloc).
 *  @param count Receives the number of edges.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_complete_graph_edges(size_t n, size_t** edges, size_t* count);

/** @brief Counts every simple path from @p start to @p goal by recursive backtracking.
 *  @param n Vertices.
 *  @param edges Interleaved edge pairs.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param directed Whether edges are directed.
 *  @param node_limit Most search nodes (0 for none).
 *  @param out Receives the totals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("count_simple_paths: vertex out of range",
 *          "backtracking: edge endpoint out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_count_simple_paths(size_t n, const size_t* edges,
                                                                         size_t edge_count, size_t start, size_t goal,
                                                                         bool directed, uint64_t node_limit,
                                                                         datamunge_algorithms_SimplePathCount* out);

/** @brief Searches for a Hamiltonian path starting at @p start (undirected).
 *  @param n Vertices.
 *  @param edges Interleaved edge pairs.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param order Neighbour order.
 *  @param prune Abandon partial paths whose unvisited vertices are not all reachable.
 *  @param node_limit Most search nodes (0 for none).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamiltonian_path: start out of range",
 *          "backtracking: edge endpoint out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamiltonian_path(size_t n, const size_t* edges,
                                                                       size_t edge_count, size_t start,
                                                                       datamunge_algorithms_BranchOrder order,
                                                                       bool prune, uint64_t node_limit,
                                                                       datamunge_algorithms_HamiltonianSearch* out);

/** @brief Releases a search result's path and zeroes it (NULL is accepted).  @param search The result. */
DATAMUNGE_C_API void datamunge_algorithms_HamiltonianSearch_free(datamunge_algorithms_HamiltonianSearch* search);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BACKTRACKING_H */
