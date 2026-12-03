/** @file subgraph_isomorphism.h
 *  @brief Subgraph isomorphism (adjacency-preserving injection of a pattern graph into a target
 *         graph) by increasing-index backtracking with degree and assigned-edge pruning, work
 *         counters and an optional decision history.
 *
 *  Graphs are undirected adjacency lists; lists are symmetrized, duplicate edges merged and
 *  self-loops ignored. The match need not be induced (only pattern edges are required).
 *
 *  C++: datamunge/algorithms/subgraph_isomorphism.hpp wraps this API
 *  (datamunge::algorithms::subgraph_isomorphism_run, subgraph_isomorphism_trace,
 *  subgraph_isomorphism, subgraph_cycle_graph).
 *
 *  Reference: J. R. Ullmann (1976), An Algorithm for Subgraph Isomorphism, J. ACM 23(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_SUBGRAPH_ISOMORPHISM_H
#define DATAMUNGE_ALGORITHMS_SUBGRAPH_ISOMORPHISM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed adjacency lists: rows[u] holds sizes[u] neighbor ids. */
typedef struct datamunge_algorithms_SubgraphAdjacency {
  const int* const* rows; /**< Neighbor lists. */
  const size_t* sizes;    /**< List lengths. */
  size_t count;           /**< Number of lists. */
} datamunge_algorithms_SubgraphAdjacency;

/** @brief Geometry, search and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_SubgraphOptions {
  size_t max_matrix_cells;     /**< Pattern plus target squares (default 1000000). */
  size_t max_pattern_vertices; /**< Pattern order (default 512; 1024 is always enforced). */
  size_t max_candidate_trials; /**< Candidates inspected (default 20000000). */
  size_t max_history_values;   /**< Records, mappings and matrices when tracing (default 1000000). */
} datamunge_algorithms_SubgraphOptions;

/** @brief One search event. */
typedef struct datamunge_algorithms_SubgraphStep {
  size_t depth;       /**< Pattern position. */
  int target;         /**< Candidate (-1 for success). */
  const char* action; /**< "used-prune", "degree-prune", "edge-prune", "assign", "backtrack" or "success". */
  int* mapping;       /**< Pattern-order mapping after the event, -1 unassigned (owned by the run). */
} datamunge_algorithms_SubgraphStep;

/** @brief Search result and counters. Release with datamunge_algorithms_SubgraphRun_free(). */
typedef struct datamunge_algorithms_SubgraphRun {
  bool found;                  /**< A complete injection was found. */
  int* mapping;                /**< Target of each pattern vertex (mapping_size = pattern order when found, else 0). */
  size_t mapping_size;         /**< Length of mapping. */
  bool* target_matched;        /**< Targets used by the match (all false on failure). */
  size_t target_count;         /**< Target order. */
  int* pattern_degrees;        /**< Normalized pattern degrees (computed unless pattern > target). */
  size_t pattern_degree_count; /**< Length of pattern_degrees. */
  int* target_degrees;         /**< Normalized target degrees. */
  size_t target_degree_count;  /**< Length of target_degrees. */
  size_t candidate_trials;     /**< Candidates inspected. */
  size_t used_prunes;          /**< Candidates already assigned. */
  size_t degree_prunes;        /**< Candidates of too small degree. */
  size_t assigned_pair_visits; /**< Mapped positions examined. */
  size_t required_edge_tests;  /**< Target adjacency reads for pattern edges. */
  size_t adjacency_prunes;     /**< Candidates missing a required edge. */
  size_t assignments;          /**< Assignments made. */
  size_t backtracks;           /**< Assignments undone. */
  char* pattern_matrix;        /**< pattern_order^2 zero/one adjacency (trace only). */
  size_t pattern_order;        /**< Order of pattern_matrix (0 when absent). */
  char* target_matrix;         /**< target_order^2 zero/one adjacency (trace only). */
  size_t target_order;         /**< Order of target_matrix (0 when absent). */
  datamunge_algorithms_SubgraphStep* steps; /**< Events (trace only). */
  size_t step_count;           /**< Number of events. */
  int* step_mappings;          /**< Storage behind steps[k].mapping. */
} datamunge_algorithms_SubgraphRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SubgraphOptions datamunge_algorithms_SubgraphOptions_default(void);

/** @brief Finds the first injection in increasing pattern and target index order.
 *  @param np Pattern order (count of pattern lists).
 *  @param pattern Pattern lists.
 *  @param ng Target order.
 *  @param target Target lists.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("subgraph: complete rows", "subgraph: endpoint");
 *          DATAMUNGE_LENGTH_ERROR ("subgraph: complete geometry/depth", "subgraph: matrix policy",
 *          "subgraph: candidate policy", "subgraph: counter capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_subgraph_isomorphism_run(
    int np, datamunge_algorithms_SubgraphAdjacency pattern, int ng, datamunge_algorithms_SubgraphAdjacency target,
    const datamunge_algorithms_SubgraphOptions* options, datamunge_algorithms_SubgraphRun* out);

/** @brief As datamunge_algorithms_subgraph_isomorphism_run(), also recording matrices and events
 *         (additional DATAMUNGE_LENGTH_ERROR "subgraph: capture capacity", "subgraph: capture matrices",
 *         "subgraph: history", "subgraph: history capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_subgraph_isomorphism_trace(
    int np, datamunge_algorithms_SubgraphAdjacency pattern, int ng, datamunge_algorithms_SubgraphAdjacency target,
    const datamunge_algorithms_SubgraphOptions* options, datamunge_algorithms_SubgraphRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SubgraphRun_free(datamunge_algorithms_SubgraphRun* run);

/** @brief Cycle C_n as lists: vertex i lists (i - 1) mod n then (i + 1) mod n.
 *  @param n Order, 3..100000.
 *  @param out Receives 2n ids, two per vertex (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("subgraph: cycle order");
 *          DATAMUNGE_LENGTH_ERROR ("subgraph: cycle count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_subgraph_cycle_graph(size_t n, int** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUBGRAPH_ISOMORPHISM_H */
