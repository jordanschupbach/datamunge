/** @file tarjan_scc.h
 *  @brief Tarjan's strongly connected components with an explicit DFS stack: discovery numbers,
 *         low-links, pop-order component ids, work counters and an optional state record.
 *
 *  Adjacency input is a row view (one pointer and one length per vertex).
 *
 *  C++: datamunge/algorithms/tarjan_scc.hpp wraps this API (datamunge::algorithms::tarjan_scc_run,
 *  tarjan_scc_trace, tarjan_scc).
 *
 *  Reference: R. E. Tarjan (1972), Depth-First Search and Linear Graph Algorithms, SIAM J. Comput. 1(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_TARJAN_SCC_H
#define DATAMUNGE_ALGORITHMS_TARJAN_SCC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed directed adjacency list (rows[i] has sizes[i] successors). */
typedef struct datamunge_algorithms_TarjanSCCAdjacency {
  const int* const* rows; /**< Successor lists. */
  const size_t* sizes;    /**< List lengths. */
  size_t count;           /**< Number of rows. */
} datamunge_algorithms_TarjanSCCAdjacency;

/** @brief Geometry and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_TarjanSCCOptions {
  size_t max_vertices; /**< Vertices (default 1000000). */
  size_t max_edges;    /**< Adjacency entries (default 20000000). */
  size_t max_records;  /**< Captured events (default 1000000). */
} datamunge_algorithms_TarjanSCCOptions;

/** @brief One state event. */
typedef struct datamunge_algorithms_TarjanSCCStep {
  const char* action; /**< Static "discover", "edge", "back-edge", "pop", "finish" or "propagate". */
  int vertex;         /**< Event vertex. */
  int other;          /**< Edge endpoint or finished child, -1 without partner. */
  int discovery;      /**< Discovery number of the vertex. */
  int low;            /**< Current low-link of the vertex. */
  int component;      /**< Assigned component, -1 while unassigned. */
  size_t active;      /**< SCC-stack size after the event. */
} datamunge_algorithms_TarjanSCCStep;

/** @brief Components, low-links, counters and history. Release with datamunge_algorithms_TarjanSCCRun_free(). */
typedef struct datamunge_algorithms_TarjanSCCRun {
  int* components;            /**< Pop-order component id per vertex. */
  int* discovery;             /**< Discovery number per vertex. */
  int* low;                   /**< Final low-link per vertex. */
  size_t vertex_count;        /**< n. */
  size_t component_count;     /**< Components. */
  size_t discoveries;         /**< First visits (n). */
  size_t edge_visits;         /**< Processed adjacency entries. */
  size_t active_edge_updates; /**< On-stack edge low-link updates. */
  size_t child_propagations;  /**< Child low-link propagations. */
  size_t peak_frames;         /**< Largest DFS stack. */
  datamunge_algorithms_TarjanSCCStep* steps; /**< Events (trace only). */
  size_t step_count;          /**< Number of events. */
} datamunge_algorithms_TarjanSCCRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_TarjanSCCOptions datamunge_algorithms_TarjanSCCOptions_default(void);

/** @brief Strongly connected components of the graph on @p n vertices.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Tarjan SCC rows", "Tarjan SCC neighbor");
 *          DATAMUNGE_LENGTH_ERROR ("Tarjan SCC vertices", "Tarjan SCC edge capacity", "Tarjan SCC edges");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tarjan_scc_run(int n, datamunge_algorithms_TarjanSCCAdjacency adj,
                                                                     const datamunge_algorithms_TarjanSCCOptions* options,
                                                                     datamunge_algorithms_TarjanSCCRun* out);

/** @brief As datamunge_algorithms_tarjan_scc_run(), also recording every event
 *         (additional DATAMUNGE_LENGTH_ERROR "Tarjan SCC history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tarjan_scc_trace(int n, datamunge_algorithms_TarjanSCCAdjacency adj,
                                                                       const datamunge_algorithms_TarjanSCCOptions* options,
                                                                       datamunge_algorithms_TarjanSCCRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_TarjanSCCRun_free(datamunge_algorithms_TarjanSCCRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TARJAN_SCC_H */
