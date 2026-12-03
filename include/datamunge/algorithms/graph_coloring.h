/** @file graph_coloring.h
 *  @brief Greedy first-fit vertex coloring in descending-degree (Welsh-Powell) order, with work
 *         counters and an optional event history.
 *
 *  Edges are interleaved (u, v) pairs; self-loops are ignored and parallel edges count toward
 *  degree.
 *
 *  C++: datamunge/algorithms/graph_coloring.hpp wraps this API.
 *
 *  Reference: D. J. A. Welsh and M. B. Powell (1967), An upper bound for the chromatic number of a
 *  graph and its application to timetabling problems, The Computer Journal 10(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_GRAPH_COLORING_H
#define DATAMUNGE_ALGORITHMS_GRAPH_COLORING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_ColoringOptions {
  size_t max_vertices; /**< Vertex cap. */
  size_t max_edges;    /**< Edge-record cap. */
  size_t max_events;   /**< Event cap (trace only). */
} datamunge_algorithms_ColoringOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_ColoringWork {
  size_t vertices;          /**< Vertex count. */
  size_t edge_records;      /**< Edge records, including loops and duplicates. */
  size_t ignored_loops;     /**< Skipped self-loops. */
  size_t adjacency_entries; /**< Adjacency entries, two per non-loop record. */
  size_t sort_comparisons;  /**< Degree/index comparator calls of the (merge) sort. */
  size_t marker_slots;      /**< Availability slots, sum(degree + 1). */
  size_t neighbor_visits;   /**< Adjacency entries inspected. */
  size_t marker_writes;     /**< Marker writes from colored neighbors. */
  size_t color_probes;      /**< Availability reads, including the first free color. */
  size_t assignments;       /**< Vertex assignments. */
  size_t max_degree;        /**< Largest adjacency-list length. */
} datamunge_algorithms_ColoringWork;

/** @brief Event kind (C++ ColoringAction). */
typedef enum datamunge_algorithms_ColoringAction {
  DATAMUNGE_ALGORITHMS_COLORING_NEIGHBOR = 0, /**< Inspect one adjacency entry. */
  DATAMUNGE_ALGORITHMS_COLORING_PROBE = 1,    /**< Read one availability marker. */
  DATAMUNGE_ALGORITHMS_COLORING_ASSIGN = 2    /**< Store the vertex label. */
} datamunge_algorithms_ColoringAction;

/** @brief One sweep event. */
typedef struct datamunge_algorithms_ColoringEvent {
  datamunge_algorithms_ColoringAction action; /**< Operation. */
  size_t vertex;                              /**< Current vertex. */
  size_t neighbor;                            /**< Inspected neighbor (neighbor events), else 0. */
  size_t color;                               /**< Label or probe, 0 for uncolored neighbors. */
  int colored;                                /**< Neighbor already colored (neighbor events). */
  int flag;                                   /**< Marker written (neighbor) or blocked (probe). */
} datamunge_algorithms_ColoringEvent;

/** @brief Coloring, degrees, order and work. Release with
 *         datamunge_algorithms_ColoringAnalysis_free(). */
typedef struct datamunge_algorithms_ColoringAnalysis {
  size_t* color;                          /**< Label per vertex (n values). */
  size_t num_colors;                      /**< Palette size (0 only for n = 0). */
  size_t* degree;                         /**< Adjacency length per vertex. */
  size_t* order;                          /**< Processing order. */
  size_t n;                               /**< Vertex count (length of the arrays). */
  datamunge_algorithms_ColoringWork work; /**< Work counters. */
} datamunge_algorithms_ColoringAnalysis;

/** @brief Analysis plus events. Release with datamunge_algorithms_ColoringTrace_free(). */
typedef struct datamunge_algorithms_ColoringTrace {
  datamunge_algorithms_ColoringAnalysis analysis; /**< The analysis. */
  datamunge_algorithms_ColoringEvent* events;     /**< Events in order. */
  size_t event_count;                             /**< Number of events. */
} datamunge_algorithms_ColoringTrace;

/** @brief Greedy first-fit coloring in order of descending degree, then ascending ID.
 *  @param n Vertex count.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param options Caps.
 *  @param out Receives the analysis (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("greedy_coloring: edge endpoint out of range (must be < n)");
 *          DATAMUNGE_LENGTH_ERROR ("coloring complete input limit", "coloring count overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_greedy_coloring_analyze(
    size_t n, const size_t* edges, size_t edge_count, datamunge_algorithms_ColoringOptions options,
    datamunge_algorithms_ColoringAnalysis* out);

/** @brief datamunge_algorithms_greedy_coloring_analyze() recording every sweep event.
 *  @param n Vertex count.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the analysis, plus DATAMUNGE_LENGTH_ERROR ("coloring event quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_greedy_coloring_trace(size_t n, const size_t* edges,
                                                                            size_t edge_count,
                                                                            datamunge_algorithms_ColoringOptions options,
                                                                            datamunge_algorithms_ColoringTrace* out);

/** @brief Whether @p color is a proper coloring (loops ignored; invalid input is improper).
 *  @param n Vertex count.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param color Labels.
 *  @param color_size Length of @p color (must be n).
 *  @return Nonzero when proper. */
DATAMUNGE_C_API int datamunge_algorithms_is_proper_coloring(size_t n, const size_t* edges, size_t edge_count,
                                                            const size_t* color, size_t color_size);

/** @brief Releases an analysis (accepts NULL) and zeroes it.
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_ColoringAnalysis_free(datamunge_algorithms_ColoringAnalysis* analysis);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ColoringTrace_free(datamunge_algorithms_ColoringTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GRAPH_COLORING_H */
