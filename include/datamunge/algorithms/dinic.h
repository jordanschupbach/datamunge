/** @file dinic.h
 *  @brief Dinic maximum flow (BFS level graphs, iterative current-arc DFS blocking flows) with an
 *         execution trace, an independent flow/cut certificate and path-network generators.
 *
 *  C++: datamunge/algorithms/dinic.hpp wraps this API (datamunge::algorithms::dinic_max_flow,
 *  dinic_max_flow_trace, max_flow_certificate, dinic_disjoint_paths, dinic_staircase_paths).
 *  Edges and results reuse the Edmonds-Karp types of edmonds_karp.h; Dinic's
 *  `min_cut_source_side` lists the final residual BFS order (not sorted).
 */
#ifndef DATAMUNGE_ALGORITHMS_DINIC_H
#define DATAMUNGE_ALGORITHMS_DINIC_H

#include <datamunge/algorithms/edmonds_karp.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A flow network. Library-produced networks own @c edges; release with
 *  datamunge_algorithms_FlowNetwork_free(). */
typedef struct datamunge_algorithms_FlowNetwork {
  size_t vertex_count;                 /**< Number of vertices. */
  datamunge_algorithms_FlowEdge* edges; /**< Directed capacities in input order. */
  size_t edge_count;                   /**< Number of edges. */
  size_t source;                       /**< Source id. */
  size_t sink;                         /**< Sink id. */
} datamunge_algorithms_FlowNetwork;

/** @brief Logical counters. */
typedef struct datamunge_algorithms_DinicWork {
  size_t bfs_calls;            /**< Searches, including the final unsuccessful one. */
  size_t blocking_phases;      /**< Searches that reached the sink. */
  size_t bfs_arc_inspections;  /**< Residual arcs inspected by all BFS traversals. */
  size_t dfs_arc_inspections;  /**< Current-arc tests by the DFS. */
  size_t current_arc_advances; /**< Current-pointer increments. */
  size_t augmentations;        /**< Positive path pushes. */
  size_t path_arc_updates;     /**< Sum of pushed path lengths. */
  size_t max_path_edges;       /**< Longest augmenting path. */
} datamunge_algorithms_DinicWork;

/** @brief One residual update of a push. */
typedef struct datamunge_algorithms_DinicPathArc {
  size_t input_edge;      /**< Original edge index. */
  size_t from;            /**< Residual tail. */
  size_t to;              /**< Residual head. */
  bool reverse;           /**< Whether the reverse (cancelling) arc was used. */
  double residual_before; /**< Used arc capacity before the push. */
  double residual_after;  /**< After the push. */
  double paired_before;   /**< Opposite arc capacity before the push. */
  double paired_after;    /**< After the push. */
} datamunge_algorithms_DinicPathArc;

/** @brief One augmenting push; its arcs are `path_arcs[path_begin, path_begin + path_count)`. */
typedef struct datamunge_algorithms_DinicAugmentation {
  size_t phase;       /**< Owning phase index. */
  double amount;      /**< Path bottleneck. */
  double flow_before; /**< Total flow before the push. */
  double flow_after;  /**< Total flow after the push. */
  size_t path_begin;  /**< First arc in the trace's path_arcs. */
  size_t path_count;  /**< Number of arcs. */
} datamunge_algorithms_DinicAugmentation;

/** @brief One BFS phase; its levels are `levels[phase * vertex_count, ...)` of the trace. */
typedef struct datamunge_algorithms_DinicPhase {
  size_t sink_level;           /**< Sink distance, or vertex_count on failure. */
  size_t augmentation_begin;   /**< First associated augmentation. */
  size_t augmentation_count;   /**< Number of associated pushes. */
  double flow_before;          /**< Flow entering the phase. */
  double flow_after;           /**< Flow after the phase. */
  size_t bfs_arc_inspections;  /**< Arc visits in this BFS. */
  size_t dfs_arc_inspections;  /**< Arc tests in this phase's DFS. */
  size_t current_arc_advances; /**< Current-pointer advances in this phase. */
} datamunge_algorithms_DinicPhase;

/** @brief Complete execution record. Release with datamunge_algorithms_DinicTrace_free(). */
typedef struct datamunge_algorithms_DinicTrace {
  datamunge_algorithms_FlowNetwork network;               /**< Copy of the input. */
  datamunge_algorithms_MaxFlowResult result;              /**< Same result as the plain call. */
  datamunge_algorithms_DinicWork work;                    /**< Counters. */
  datamunge_algorithms_DinicPhase* phases;                /**< Phases including the final failed BFS. */
  size_t phase_count;                                     /**< Number of phases. */
  size_t* levels;                                         /**< phase_count x vertex_count BFS levels. */
  datamunge_algorithms_DinicAugmentation* augmentations;  /**< Pushes. */
  size_t augmentation_count;                              /**< Number of pushes. */
  datamunge_algorithms_DinicPathArc* path_arcs;           /**< All pushes' arcs. */
  size_t path_arc_count;                                  /**< Number of arcs. */
} datamunge_algorithms_DinicTrace;

/** @brief Independent feasibility/optimality diagnostics. Release with
 *  datamunge_algorithms_FlowCertificate_free(). */
typedef struct datamunge_algorithms_FlowCertificate {
  double cut_capacity;           /**< Capacity crossing the supplied cut. */
  double max_capacity_violation; /**< max(0, -flow, flow - capacity). */
  double max_conservation_error; /**< Max |net outflow| at nonterminals. */
  double source_net_flow;        /**< Net source outflow. */
  double sink_net_flow;          /**< Net sink inflow. */
  double value_balance_error;    /**< Max source/sink disagreement with the value. */
  double duality_gap;            /**< cut_capacity - max_flow. */
  bool cut_separates;            /**< Cut has the source and not the sink. */
  bool feasible;                 /**< Capacity, conservation, balance and sign checks pass. */
  bool optimal_within_tolerance; /**< Feasible, separating and |gap| <= tolerance. */
  size_t* crossing_edges;        /**< Crossing edge indices. */
  size_t crossing_count;         /**< Number of crossing edges. */
} datamunge_algorithms_FlowCertificate;

/** @brief Releases @p g's edges and zeroes it (NULL is allowed).  @param g The network. */
DATAMUNGE_C_API void datamunge_algorithms_FlowNetwork_free(datamunge_algorithms_FlowNetwork* g);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DinicTrace_free(datamunge_algorithms_DinicTrace* t);
/** @brief Releases @p c's array and zeroes it (NULL is allowed).  @param c The certificate. */
DATAMUNGE_C_API void datamunge_algorithms_FlowCertificate_free(datamunge_algorithms_FlowCertificate* c);

/** @brief Dinic maximum flow.
 *  @param vertex_count Number of vertices.
 *  @param edges Directed finite nonnegative capacities (may be NULL when @p edge_count is 0).
 *  @param edge_count Number of edges.
 *  @param source Source id.
 *  @param sink Distinct sink id.
 *  @param out Receives the result; release with datamunge_algorithms_MaxFlowResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Dinic: distinct valid terminals required",
 *          "Dinic: invalid finite capacity edge"); DATAMUNGE_LENGTH_ERROR ("Dinic: residual pool
 *          capacity", "Dinic: count overflow"); DATAMUNGE_OVERFLOW ("Dinic: flow/residual sum
 *          overflow", "Dinic: invalid residual subtraction"); DATAMUNGE_RUNTIME_ERROR ("Dinic: lost
 *          positive addition progress", "Dinic: lost positive subtraction progress");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dinic_max_flow(size_t vertex_count,
                                                                    const datamunge_algorithms_FlowEdge* edges,
                                                                    size_t edge_count, size_t source, size_t sink,
                                                                    datamunge_algorithms_MaxFlowResult* out);

/** @brief As datamunge_algorithms_dinic_max_flow(), recording phases and pushes.
 *  @param vertex_count Number of vertices.
 *  @param edges Edges.
 *  @param edge_count Number of edges.
 *  @param source Source id.
 *  @param sink Sink id.
 *  @param max_trace_entries Cap on (n + 1) per phase plus (path + 1) per push; 0 disables.
 *  @param out Receives the trace; release with datamunge_algorithms_DinicTrace_free().
 *  @return As the plain call; DATAMUNGE_LENGTH_ERROR ("Dinic: actual history entry cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dinic_max_flow_trace(
    size_t vertex_count, const datamunge_algorithms_FlowEdge* edges, size_t edge_count, size_t source, size_t sink,
    size_t max_trace_entries, datamunge_algorithms_DinicTrace* out);

/** @brief Checks a claimed flow and cut against the network (long double accumulation).
 *  @param vertex_count Number of vertices.
 *  @param edges Edges.
 *  @param edge_count Number of edges.
 *  @param source Source id.
 *  @param sink Sink id.
 *  @param max_flow Claimed value.
 *  @param edge_flow Claimed per-edge flows.
 *  @param edge_flow_count Their count (must equal @p edge_count).
 *  @param cut Claimed source-side vertices.
 *  @param cut_count Their count.
 *  @param tolerance Finite nonnegative tolerance.
 *  @param out Receives the certificate; release with datamunge_algorithms_FlowCertificate_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (network errors as Dinic, "flow certificate:
 *          invalid controls/result", "flow certificate: invalid/duplicate cut vertex", "flow
 *          certificate: nonfinite edge flow"); DATAMUNGE_OVERFLOW ("flow certificate: summary
 *          overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_flow_certificate(
    size_t vertex_count, const datamunge_algorithms_FlowEdge* edges, size_t edge_count, size_t source, size_t sink,
    double max_flow, const double* edge_flow, size_t edge_flow_count, const size_t* cut, size_t cut_count,
    double tolerance, datamunge_algorithms_FlowCertificate* out);

/** @brief @p paths vertex-disjoint source-to-sink paths of @p length edges (source 0, sink 1).
 *  @param paths Number of paths.
 *  @param length Edges per path (positive).
 *  @param capacity Common finite nonnegative capacity.
 *  @param max_edges Edge cap (0 disables).
 *  @param out Receives the network; release with datamunge_algorithms_FlowNetwork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("flow paths: invalid length/capacity");
 *          DATAMUNGE_LENGTH_ERROR ("Dinic: count overflow", "flow paths: complete network count
 *          limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dinic_disjoint_paths(size_t paths, size_t length,
                                                                          double capacity, size_t max_edges,
                                                                          datamunge_algorithms_FlowNetwork* out);

/** @brief Paths of lengths 1..@p paths with unit capacities (source 0, sink 1).
 *  @param paths Number of paths.
 *  @param max_edges Edge cap (0 disables).
 *  @param out Receives the network; release with datamunge_algorithms_FlowNetwork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Dinic: count overflow", "flow paths: complete
 *          network count limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dinic_staircase_paths(size_t paths, size_t max_edges,
                                                                           datamunge_algorithms_FlowNetwork* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DINIC_H */
