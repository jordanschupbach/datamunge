/** @file johnson.h
 *  @brief Johnson all-pairs shortest paths (Bellman-Ford potentials, reweighting, Dijkstra per
 *         source, restoration) in long double working precision, with work counts and events.
 *
 *  C++: datamunge/algorithms/johnson.hpp wraps this API.
 *
 *  Reference: Johnson (1977), Efficient algorithms for shortest paths in sparse networks, JACM 24(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_JOHNSON_H
#define DATAMUNGE_ALGORITHMS_JOHNSON_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief All-pairs distances. */
typedef struct datamunge_algorithms_JohnsonAllPairsResult {
  size_t n;                /**< Vertex count. */
  double* distance;        /**< Row-major n x n distances (infinity when unreachable or on a negative cycle). */
  bool has_negative_cycle; /**< Global negative-cycle detection. */
} datamunge_algorithms_JohnsonAllPairsResult;

/** @brief Complete-record and event ceilings (zero disables each). */
typedef struct datamunge_algorithms_JohnsonOptions {
  size_t max_input_records;  /**< n + m ceiling. */
  size_t max_distance_cells; /**< n * n ceiling. */
  size_t max_events;         /**< Event ceiling (trace only). */
} datamunge_algorithms_JohnsonOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_JohnsonWork {
  size_t matrix_cells;      /**< Output cells. */
  size_t potential_passes;  /**< Completed potential passes. */
  size_t potential_checks;  /**< Potential relaxation attempts. */
  size_t potential_updates; /**< Strict potential decreases. */
  size_t reweighted_edges;  /**< Reweight operations. */
  size_t heap_pushes;       /**< Seeds plus insertions. */
  size_t heap_pops;         /**< All pops. */
  size_t stale_pops;        /**< Stale pops. */
  size_t dijkstra_checks;   /**< Edges examined from nonstale pops. */
  size_t dijkstra_updates;  /**< Strict reduced-distance decreases. */
  size_t restored_cells;    /**< Restored finite labels. */
} datamunge_algorithms_JohnsonWork;

/** @brief Result, potentials, reduced weights and work. Release with
 *         datamunge_algorithms_JohnsonAnalysis_free(). */
typedef struct datamunge_algorithms_JohnsonAnalysis {
  datamunge_algorithms_JohnsonAllPairsResult result; /**< Distances and cycle flag. */
  long double* potentials;                           /**< Final potentials (result.n entries). */
  long double* reduced_weights;                      /**< Reduced weights in edge order (empty on a cycle). */
  size_t reduced_count;                              /**< Number of reduced weights. */
  datamunge_algorithms_JohnsonWork work;             /**< Counters. */
} datamunge_algorithms_JohnsonAnalysis;

/** @brief Operation kind of an event. */
typedef enum datamunge_algorithms_JohnsonAction {
  DATAMUNGE_ALGORITHMS_JOHNSON_POTENTIAL = 0, /**< Potential edge attempt. */
  DATAMUNGE_ALGORITHMS_JOHNSON_REWEIGHT = 1,  /**< Edge reweighting. */
  DATAMUNGE_ALGORITHMS_JOHNSON_SEED = 2,      /**< Source initialization. */
  DATAMUNGE_ALGORITHMS_JOHNSON_POP = 3,       /**< Heap removal. */
  DATAMUNGE_ALGORITHMS_JOHNSON_RELAX = 4,     /**< Outgoing edge attempt. */
  DATAMUNGE_ALGORITHMS_JOHNSON_RESTORE = 5    /**< Output restoration. */
} datamunge_algorithms_JohnsonAction;

/** @brief One operation. */
typedef struct datamunge_algorithms_JohnsonEvent {
  datamunge_algorithms_JohnsonAction action; /**< Kind. */
  size_t pass;                               /**< Potential pass. */
  size_t source;                             /**< Dijkstra/restore source. */
  size_t edge;                               /**< Edge index. */
  size_t u;                                  /**< Origin or pop vertex. */
  size_t v;                                  /**< Target or pop vertex. */
  long double before;                        /**< Value before. */
  long double candidate;                     /**< Computed candidate. */
  long double after;                         /**< Value after. */
  bool stale;                                /**< Stale decision (Pop only). */
} datamunge_algorithms_JohnsonEvent;

/** @brief Analysis, input copy and events. Release with datamunge_algorithms_JohnsonTrace_free(). */
typedef struct datamunge_algorithms_JohnsonTrace {
  datamunge_algorithms_JohnsonAnalysis analysis; /**< Analysis. */
  size_t vertex_count;                           /**< Vertex count. */
  datamunge_algorithms_WeightedEdge* edges;      /**< Copy of the input edges. */
  size_t edge_count;                             /**< Number of edges. */
  datamunge_algorithms_JohnsonEvent* events;     /**< Events. */
  size_t event_count;                            /**< Number of events. */
} datamunge_algorithms_JohnsonTrace;

/** @brief Releases @p a's arrays and zeroes it (NULL is allowed).
 *  @param a The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_JohnsonAnalysis_free(datamunge_algorithms_JohnsonAnalysis* a);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_JohnsonTrace_free(datamunge_algorithms_JohnsonTrace* t);

/** @brief Runs Johnson's algorithm.
 *  @param n Vertex count.
 *  @param edges Directed edges with finite weights; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param options Ceilings (max_events ignored).
 *  @param out Receives the analysis; release with datamunge_algorithms_JohnsonAnalysis_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "Johnson invalid edge"; DATAMUNGE_LENGTH_ERROR for
 *          shape overflow or a ceiling; DATAMUNGE_OVERFLOW for produced arithmetic overflow;
 *          DATAMUNGE_DOMAIN_ERROR for a negative rounded reduced weight; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_johnson_analyze(size_t n,
                                                                      const datamunge_algorithms_WeightedEdge* edges,
                                                                      size_t edge_count,
                                                                      datamunge_algorithms_JohnsonOptions options,
                                                                      datamunge_algorithms_JohnsonAnalysis* out);

/** @brief As datamunge_algorithms_johnson_analyze(), recording every operation (admitted before it runs).
 *  @param n Vertex count.
 *  @param edges Directed edges.
 *  @param edge_count Number of edges.
 *  @param options Ceilings.
 *  @param out Receives the trace; release with datamunge_algorithms_JohnsonTrace_free().
 *  @return As the analysis; DATAMUNGE_LENGTH_ERROR "Johnson actual event ceiling". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_johnson_trace(size_t n,
                                                                    const datamunge_algorithms_WeightedEdge* edges,
                                                                    size_t edge_count,
                                                                    datamunge_algorithms_JohnsonOptions options,
                                                                    datamunge_algorithms_JohnsonTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_JOHNSON_H */
