/** @file transitive_closure.h
 *  @brief Checked Warshall transitive closure with work/history policies and phase capture.
 *
 *  C++: datamunge/algorithms/transitive_closure.hpp wraps this API.
 *
 *  Reference: Warshall, A Theorem on Boolean Matrices, JACM 9 (1962), 11-12.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRANSITIVE_CLOSURE_H
#define DATAMUNGE_ALGORITHMS_TRANSITIVE_CLOSURE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Matrix, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_ClosureOptions {
  size_t max_cells;          /**< n*n cells (default 1000000). */
  size_t max_updates;        /**< Executed inner updates (default 200000000). */
  size_t max_history_values; /**< Phase records plus copied bits (default 1000000). */
} datamunge_algorithms_ClosureOptions;

/** @brief Reachability after processing one intermediate vertex. */
typedef struct datamunge_algorithms_ClosurePhase {
  size_t intermediate;      /**< Intermediate vertex k. */
  size_t candidate_updates; /**< Cumulative inner updates through this phase. */
  size_t new_paths;         /**< Cumulative false-to-true updates through this phase. */
  unsigned char* after;     /**< Row-major n*n 0/1 matrix after k (NULL when n is 0). */
} datamunge_algorithms_ClosurePhase;

/** @brief Final reachability, counters and optional phases.
 *  Release with datamunge_algorithms_ClosureRun_free(). */
typedef struct datamunge_algorithms_ClosureRun {
  size_t n;                                   /**< Vertex count. */
  unsigned char* reachable;                   /**< Row-major n*n 0/1 matrix (NULL when n is 0). */
  size_t seeded_edges;                        /**< Edge assignments, including duplicates. */
  size_t row_tests;                           /**< Outer r[i][k] checks, n*n. */
  size_t candidate_updates;                   /**< Inner updates when r[i][k] was true. */
  size_t new_paths;                           /**< False-to-true inner updates. */
  datamunge_algorithms_ClosurePhase* phases;  /**< Captured phases (trace only), else NULL. */
  size_t phase_count;                         /**< Number of phases. */
} datamunge_algorithms_ClosureRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_ClosureOptions datamunge_algorithms_ClosureOptions_default(void) {
  datamunge_algorithms_ClosureOptions o;
  o.max_cells = 1000000;
  o.max_updates = 200000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Directed reachability through the checked Warshall kernel.
 *  @param n Vertex count.
 *  @param edges Interleaved directed endpoint pairs (u0, v0, u1, v1, ...); may be NULL when
 *         @p edge_count is 0.
 *  @param edge_count Number of pairs.
 *  @param reflexive Nonzero to seed the diagonal.
 *  @param options Policies.
 *  @param capture Nonzero to record a matrix after every intermediate vertex.
 *  @param out Receives the run; release with datamunge_algorithms_ClosureRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("closure endpoint");
 *          DATAMUNGE_LENGTH_ERROR ("closure square capacity", "closure matrix",
 *          "closure complete phase history", "closure actual updates"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_transitive_closure_run(
    size_t n, const size_t* edges, size_t edge_count, int reflexive,
    datamunge_algorithms_ClosureOptions options, int capture, datamunge_algorithms_ClosureRun* out);

/** @brief Releases a run's arrays (NULL is accepted) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_ClosureRun_free(datamunge_algorithms_ClosureRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRANSITIVE_CLOSURE_H */
