/** @file minimum_degree.h
 *  @brief Greedy minimum-current-degree elimination ordering and fixed-order fill analysis.
 *
 *  Graphs are compressed adjacency lists: row i holds entries[offsets[i] .. offsets[i+1]).
 *  Duplicates and loops are ignored; asymmetric input is interpreted as its symmetric union.
 *
 *  C++: datamunge/algorithms/minimum_degree.hpp wraps this API (minimum_degree_ordering,
 *  minimum_degree_trace, elimination_trace, minimum_degree_arrow, elimination_natural_order).
 *
 *  Reference: Tinney and Walker (1967), Direct solutions of sparse network equations by
 *  optimally ordered triangular factorization, Proc. IEEE 55, 1801-1809.
 */
#ifndef DATAMUNGE_ALGORITHMS_MINIMUM_DEGREE_H
#define DATAMUNGE_ALGORITHMS_MINIMUM_DEGREE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One vertex elimination: indices into the trace's neighbor and fill arrays. */
typedef struct datamunge_algorithms_MinimumDegreeStep {
  int vertex;            /**< Eliminated vertex. */
  size_t neighbor_first; /**< First index of its sorted live neighbors in the trace's neighbors. */
  size_t neighbor_count; /**< Number of live neighbors. */
  size_t fill_first;     /**< First fill edge (pair index) in the trace's fill array. */
  size_t fill_count;     /**< Number of new fill edges. */
} datamunge_algorithms_MinimumDegreeStep;

/** @brief Complete elimination history. Release with datamunge_algorithms_MinimumDegreeTrace_free(). */
typedef struct datamunge_algorithms_MinimumDegreeTrace {
  size_t vertex_count;                           /**< n. */
  int* order;                                    /**< Completed permutation (n entries). */
  datamunge_algorithms_MinimumDegreeStep* steps; /**< n steps in execution order. */
  int* neighbors;                                /**< All steps' neighbors, step after step. */
  size_t neighbor_total;                         /**< Length of neighbors. */
  int* fill;                                     /**< Fill edges as (a, b) pairs, a < b (2 * fill_edges ints). */
  size_t fill_edges;                             /**< Total new undirected edges. */
  size_t pair_trials;                            /**< Neighbor-pair insertion attempts. */
  size_t captured_entries;                       /**< Captured units (input refs, rows, ids, steps, neighbors, fill). */
} datamunge_algorithms_MinimumDegreeTrace;

/** @brief Greedy minimum live degree elimination, ties broken by smallest id.
 *  @param entries Neighbor ids (offsets[n] entries).
 *  @param offsets n+1 nondecreasing offsets (NULL allowed when n is 0).
 *  @param n Vertex count.
 *  @param order Buffer of n entries receiving the permutation.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("elimination: too many vertices");
 *          DATAMUNGE_INVALID_ARGUMENT ("elimination: invalid graph ID"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimum_degree_ordering(const int* entries, const size_t* offsets,
                                                                              size_t n, int* order);

/** @brief Greedy elimination with the complete history.
 *  @param entries Neighbor ids.
 *  @param offsets n+1 offsets.
 *  @param n Vertex count.
 *  @param max_entries Capture cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_minimum_degree_ordering(), plus DATAMUNGE_LENGTH_ERROR
 *          ("elimination: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimum_degree_trace(const int* entries, const size_t* offsets,
                                                                           size_t n, size_t max_entries,
                                                                           datamunge_algorithms_MinimumDegreeTrace* out);

/** @brief Fill history of a prescribed complete elimination permutation.
 *  @param entries Neighbor ids.
 *  @param offsets n+1 offsets.
 *  @param n Vertex count.
 *  @param order The permutation.
 *  @param order_size Its length.
 *  @param max_entries Capture cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_minimum_degree_trace(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("elimination: incomplete permutation", "elimination: invalid permutation"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elimination_trace(const int* entries, const size_t* offsets,
                                                                        size_t n, const int* order, size_t order_size,
                                                                        size_t max_entries,
                                                                        datamunge_algorithms_MinimumDegreeTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MinimumDegreeTrace_free(datamunge_algorithms_MinimumDegreeTrace* trace);

/** @brief Validates an arrow-graph size (center 0 joined to every other vertex).
 *  The graph has offsets {0, n-1, n, ..., 2(n-1)}: row 0 holds 1..n-1, row i>0 holds 0.
 *  @param vertices Vertex count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("minimum_degree_arrow: negative size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimum_degree_arrow_check(int vertices);

/** @brief Builds the arrow graph in compressed form.
 *  @param vertices Vertex count.
 *  @param offsets Buffer of vertices+1 offsets (ignored when vertices is 0).
 *  @param entries Buffer of 2*(vertices-1) ids (ignored when vertices < 2).
 *  @return As datamunge_algorithms_minimum_degree_arrow_check(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimum_degree_arrow(int vertices, size_t* offsets, int* entries);

/** @brief Writes 0..vertices-1.
 *  @param vertices Vertex count.
 *  @param order Buffer of vertices entries.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("elimination_natural_order: negative size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_elimination_natural_order(int vertices, int* order);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MINIMUM_DEGREE_H */
