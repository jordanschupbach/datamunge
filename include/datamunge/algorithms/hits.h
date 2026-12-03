/** @file hits.h
 *  @brief Kleinberg's HITS hub and authority scores by paired power iteration, with work counters
 *         and optional per-iteration state capture.
 *
 *  Edges are interleaved directed (u, v) pairs: u endorses v.
 *
 *  C++: datamunge/algorithms/hits.hpp wraps this API.
 *
 *  Reference: J. M. Kleinberg (1999), Authoritative sources in a hyperlinked environment, JACM 46(5).
 */
#ifndef DATAMUNGE_ALGORITHMS_HITS_H
#define DATAMUNGE_ALGORITHMS_HITS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Why the iteration stopped (C++ HitsStop). */
typedef enum datamunge_algorithms_HitsStop {
  DATAMUNGE_ALGORITHMS_HITS_STOP_TOLERANCE = 0,      /**< Last change was below the tolerance. */
  DATAMUNGE_ALGORITHMS_HITS_STOP_ITERATION_LIMIT = 1 /**< Iteration budget exhausted. */
} datamunge_algorithms_HitsStop;

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_HitsOptions {
  size_t max_vertices;      /**< Vertex cap. */
  size_t max_edges;         /**< Edge cap. */
  size_t max_trace_entries; /**< Logical capture cap (trace only). */
} datamunge_algorithms_HitsOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_HitsWork {
  size_t authority_edges; /**< Edge additions into raw authorities. */
  size_t hub_edges;       /**< Edge additions into raw hubs. */
  size_t norm_values;     /**< Values squared in both normalizations. */
  size_t divisions;       /**< Nonzero-norm divisions. */
  size_t change_vertices; /**< Vertices visited by the change test. */
} datamunge_algorithms_HitsWork;

/** @brief Scores and run summary. Release with datamunge_algorithms_HitsRun_free(). */
typedef struct datamunge_algorithms_HitsRun {
  double* hubs;                       /**< Hub scores (n values; NULL when n = 0). */
  double* authorities;                /**< Authority scores (n values). */
  size_t n;                           /**< Vertex count. */
  size_t iterations;                  /**< Paired updates applied. */
  datamunge_algorithms_HitsStop stop; /**< Terminal branch. */
  datamunge_algorithms_HitsWork work; /**< Work counters. */
  double last_change;                 /**< Final max absolute change (0 when no step ran). */
  int has_step;                       /**< Nonzero when any update ran. */
} datamunge_algorithms_HitsRun;

/** @brief One paired update; its four score vectors are in the trace's step_values. */
typedef struct datamunge_algorithms_HitsStep {
  size_t iteration;      /**< One-based update. */
  double authority_norm; /**< Raw authority Euclidean norm. */
  double hub_norm;       /**< Raw hub Euclidean norm. */
  double change;         /**< Max component change used for stopping. */
} datamunge_algorithms_HitsStep;

/** @brief Run plus initial state and steps. Release with datamunge_algorithms_HitsTrace_free(). */
typedef struct datamunge_algorithms_HitsTrace {
  datamunge_algorithms_HitsRun run;     /**< Result. */
  double* initial_hubs;                 /**< Uniform initial hubs (n values). */
  double* initial_authorities;          /**< Uniform initial authorities (n values). */
  datamunge_algorithms_HitsStep* steps; /**< Steps in order. */
  double* step_values; /**< Per step, 4n values: raw authorities, authorities, raw hubs, hubs. */
  size_t step_count;   /**< Number of steps. */
  size_t captured_entries; /**< Logical retained units. */
} datamunge_algorithms_HitsTrace;

/** @brief Runs HITS from uniform 1/sqrt(n) scores until the max change is below @p tolerance or
 *         @p max_iterations updates have run.
 *  @param n Vertex count.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param tolerance Finite positive tolerance.
 *  @param max_iterations Update budget.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("HITS endpoint", "HITS tolerance"); DATAMUNGE_LENGTH_ERROR
 *          ("HITS policy limit", "HITS vector size", "HITS count overflow"); DATAMUNGE_OVERFLOW
 *          ("HITS nonfinite norm"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hits_run(size_t n, const size_t* edges, size_t edge_count,
                                                               double tolerance, size_t max_iterations,
                                                               datamunge_algorithms_HitsOptions options,
                                                               datamunge_algorithms_HitsRun* out);

/** @brief datamunge_algorithms_hits_run() recording every update.
 *  @param n Vertex count.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param tolerance Tolerance.
 *  @param max_iterations Update budget.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("HITS history size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hits_trace(size_t n, const size_t* edges, size_t edge_count,
                                                                 double tolerance, size_t max_iterations,
                                                                 datamunge_algorithms_HitsOptions options,
                                                                 datamunge_algorithms_HitsTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HitsRun_free(datamunge_algorithms_HitsRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HitsTrace_free(datamunge_algorithms_HitsTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HITS_H */
