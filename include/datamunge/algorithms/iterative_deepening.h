/** @file iterative_deepening.h
 *  @brief Iterative-deepening depth-first search over simple directed paths, with per-pass
 *         summaries and optional chronological events.
 *
 *  Vertices are 0..n-1 and arcs are interleaved directed (u, v) pairs, examined in input order
 *  (edge ids are input positions). Pass L explores simple path prefixes of at most L edges,
 *  marking only the vertices on the current path; a goal entry ends the pass and the search.
 *  Passes run for L = 0 .. min(max_depth, n-1). Terminals and endpoints are validated before
 *  anything is allocated.
 *
 *  C++: datamunge/algorithms/iterative_deepening.hpp wraps this API.
 *
 *  Reference: R. E. Korf (1985), Depth-first iterative-deepening: An optimal admissible tree
 *  search, Artificial Intelligence 27(1), 97-109.
 */
#ifndef DATAMUNGE_ALGORITHMS_ITERATIVE_DEEPENING_H
#define DATAMUNGE_ALGORITHMS_ITERATIVE_DEEPENING_H

#include <datamunge/algorithms/basic_path_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Kind of a recorded transition. */
typedef enum datamunge_algorithms_DeepeningEventKind {
  DATAMUNGE_ALGORITHMS_DEEPENING_PASS_START = 0, /**< A new limit is about to enter the start. */
  DATAMUNGE_ALGORITHMS_DEEPENING_ENTER = 1,      /**< A vertex was marked and pushed. */
  DATAMUNGE_ALGORITHMS_DEEPENING_EXAMINE = 2,    /**< One outgoing arc is considered. */
  DATAMUNGE_ALGORITHMS_DEEPENING_CUTOFF = 3,     /**< Non-goal entry at the depth limit. */
  DATAMUNGE_ALGORITHMS_DEEPENING_LEAVE = 4,      /**< A frame was popped and unmarked. */
  DATAMUNGE_ALGORITHMS_DEEPENING_GOAL = 5,       /**< The entered goal ends the pass. */
  DATAMUNGE_ALGORITHMS_DEEPENING_PASS_END = 6    /**< The pass ended. */
} datamunge_algorithms_DeepeningEventKind;

/** @brief Caps (zero disables each); the C++ defaults are 1e6 each. */
typedef struct datamunge_algorithms_DeepeningOptions {
  size_t max_vertices; /**< Cap on n. */
  size_t max_edges;    /**< Cap on the arc count. */
  size_t max_events;   /**< Cap on recorded events. */
} datamunge_algorithms_DeepeningOptions;

/** @brief One recorded transition. */
typedef struct datamunge_algorithms_DeepeningEvent {
  datamunge_algorithms_DeepeningEventKind kind; /**< Transition kind. */
  size_t limit;                                 /**< Current depth limit. */
  size_t vertex;                                /**< Current/new/popped vertex, or the start. */
  size_t depth;                                 /**< Its depth; zero at pass boundaries. */
  size_t neighbor;                              /**< Examined successor, or n. */
  size_t edge_index;                            /**< Arc id, or the arc count. */
  bool cycle_blocked;                           /**< Examine only: successor on the path. */
} datamunge_algorithms_DeepeningEvent;

/** @brief Summary of one pass. */
typedef struct datamunge_algorithms_DeepeningPass {
  size_t limit;          /**< Depth limit. */
  size_t entered;        /**< Path-prefix entries, including cutoffs and goals. */
  size_t edges_examined; /**< Arcs read below the limit. */
  size_t cycle_skips;    /**< Examined arcs blocked by path membership. */
  size_t cutoffs;        /**< Non-goal entries at the limit. */
  size_t maximum_stack;  /**< Largest number of active frames. */
  bool found;            /**< Goal entered in this pass. */
} datamunge_algorithms_DeepeningPass;

/** @brief Library-owned result and pass summaries. Release with
 *         datamunge_algorithms_DeepeningRun_free(). */
typedef struct datamunge_algorithms_DeepeningRun {
  datamunge_algorithms_BasicPathResult result; /**< Shallowest path; expanded sums all entries. */
  datamunge_algorithms_DeepeningPass* passes;  /**< Passes from limit 0. */
  size_t pass_count;                           /**< Number of passes. */
  size_t effective_max_depth;                  /**< min(max_depth, n - 1). */
} datamunge_algorithms_DeepeningRun;

/** @brief Library-owned run, inputs and events. Release with
 *         datamunge_algorithms_DeepeningTrace_free(). */
typedef struct datamunge_algorithms_DeepeningTrace {
  datamunge_algorithms_DeepeningRun run;        /**< Result and summaries. */
  size_t n;                                     /**< Vertex count. */
  size_t start;                                 /**< Source. */
  size_t goal;                                  /**< Target. */
  size_t* edges;                                /**< Copy of the interleaved arcs. */
  size_t edge_count;                            /**< Number of arcs. */
  datamunge_algorithms_DeepeningEvent* events;  /**< Ordered transitions. */
  size_t event_count;                           /**< Number of events. */
} datamunge_algorithms_DeepeningTrace;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_DeepeningRun_free(datamunge_algorithms_DeepeningRun* r);
/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DeepeningTrace_free(datamunge_algorithms_DeepeningTrace* t);

/** @brief Shallowest start-to-goal simple path within max_depth edges (no caps).
 *  @param n Vertex count.
 *  @param edges Interleaved directed arcs (may be NULL when edge_count is 0).
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param goal Target.
 *  @param max_depth Requested maximum depth.
 *  @param out Receives the path, the summed entry count and found.
 *  @return As datamunge_algorithms_iterative_deepening_dfs_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_iterative_deepening_dfs(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, size_t max_depth,
    datamunge_algorithms_BasicPathResult* out);

/** @brief The search with per-pass summaries.
 *  @param n Vertex count.
 *  @param edges Interleaved directed arcs.
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param goal Target.
 *  @param max_depth Requested maximum depth.
 *  @param options Graph caps (max_events is unused here).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("IDDFS terminal outside graph", "IDDFS
 *          endpoint outside graph"); DATAMUNGE_LENGTH_ERROR ("IDDFS complete graph cap",
 *          "IDDFS count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_iterative_deepening_dfs_run(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, size_t max_depth,
    datamunge_algorithms_DeepeningOptions options, datamunge_algorithms_DeepeningRun* out);

/** @brief The search with every transition recorded.
 *  @param n Vertex count.
 *  @param edges Interleaved directed arcs.
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param goal Target.
 *  @param max_depth Requested maximum depth.
 *  @param options Graph and event caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_iterative_deepening_dfs_run(), plus DATAMUNGE_LENGTH_ERROR
 *          ("IDDFS actual event cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_iterative_deepening_dfs_trace(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, size_t max_depth,
    datamunge_algorithms_DeepeningOptions options, datamunge_algorithms_DeepeningTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ITERATIVE_DEEPENING_H */
