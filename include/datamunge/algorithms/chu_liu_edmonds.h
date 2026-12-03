/** @file chu_liu_edmonds.h
 *  @brief Checked minimum rooted directed arborescences (Chu-Liu/Edmonds) with original-edge
 *         recovery, work caps and optional contraction-round snapshots.
 *
 *  Working costs use long double; incoming choices keep the first strictly cheapest arc in input
 *  order.
 *
 *  C++: datamunge/algorithms/chu_liu_edmonds.hpp wraps this API.
 *
 *  Reference: Chu and Liu (1965), On the shortest arborescence of a directed graph, Scientia
 *  Sinica 14; Edmonds (1967), Optimum branchings, J. Res. NBS 71B.
 */
#ifndef DATAMUNGE_ALGORITHMS_CHU_LIU_EDMONDS_H
#define DATAMUNGE_ALGORITHMS_CHU_LIU_EDMONDS_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief No incoming edge (root or missing choice). */
#define DATAMUNGE_ALGORITHMS_NO_BRANCHING_EDGE ((size_t)-1)

/** @brief Cost and existence verdict ({0, false} on failure). */
typedef struct datamunge_algorithms_DirectedBranchingResult {
  double total_weight; /**< Sum of selected original weights. */
  bool exists;         /**< A spanning out-arborescence exists. */
} datamunge_algorithms_DirectedBranchingResult;

/** @brief Recovered arborescence (arrays empty on failure). */
typedef struct datamunge_algorithms_DirectedArborescence {
  datamunge_algorithms_DirectedBranchingResult result; /**< Cost and verdict. */
  size_t* parent;         /**< Parent per vertex; root parents itself. */
  size_t* incoming_edges; /**< Input edge id per vertex; root uses the sentinel. */
  size_t size;            /**< Vertex count on success, else 0. */
} datamunge_algorithms_DirectedArborescence;

/** @brief Whole-call caps (zero is unlimited). */
typedef struct datamunge_algorithms_BranchingOptions {
  size_t max_phases;      /**< Incoming-choice rounds. */
  size_t max_edge_visits; /**< Incoming scan plus reweight visits. */
} datamunge_algorithms_BranchingOptions;

/** @brief One working arc. */
typedef struct datamunge_algorithms_BranchingArc {
  size_t from;           /**< Contracted tail. */
  size_t to;             /**< Contracted head. */
  long double weight;    /**< Working reduced cost. */
  size_t original_index; /**< Input edge index. */
} datamunge_algorithms_BranchingArc;

/** @brief One selected-edge cycle. */
typedef struct datamunge_algorithms_BranchingCycle {
  size_t* vertices; /**< Members in predecessor order. */
  size_t size;      /**< Number of members. */
} datamunge_algorithms_BranchingCycle;

/** @brief One incoming-choice round. */
typedef struct datamunge_algorithms_BranchingPhase {
  size_t vertex_count;                       /**< Current vertex count. */
  size_t root;                               /**< Current root. */
  datamunge_algorithms_BranchingArc* edges;  /**< Arcs before the scan. */
  size_t edge_count;                         /**< Number of arcs. */
  size_t* original_to_vertex;                /**< Component per original vertex. */
  size_t original_count;                     /**< Original vertex count. */
  size_t* incoming_edges;                    /**< Chosen edge per vertex (vertex_count entries). */
  long double* incoming_weights;             /**< Chosen cost per vertex (vertex_count entries). */
  size_t* missing_vertices;                  /**< Non-root vertices without an incoming arc. */
  size_t missing_count;                      /**< Number of missing vertices. */
  datamunge_algorithms_BranchingCycle* cycles; /**< Disjoint selected cycles. */
  size_t cycle_count;                        /**< Number of cycles. */
  size_t* component;                         /**< Next-round component ids, or NULL. */
  size_t component_count;                    /**< vertex_count when contracted, else 0. */
  long double added_cost;                    /**< Cost added to the reduced baseline. */
  long double cumulative_cost;               /**< Reduced baseline after the round. */
} datamunge_algorithms_BranchingPhase;

/** @brief Work counters. */
typedef struct datamunge_algorithms_BranchingWork {
  size_t validated_edges;        /**< Edges validated. */
  size_t phases;                 /**< Rounds, including a final failure. */
  size_t incoming_edge_visits;   /**< Incoming scan inspections. */
  size_t reweight_edge_visits;   /**< Contraction transform inspections. */
  size_t predecessor_steps;      /**< Vertices followed during cycle detection. */
  size_t cycles_contracted;      /**< Cycles contracted. */
  size_t expansion_replacements; /**< Incoming-id assignments while expanding. */
  size_t saved_vertex_entries;   /**< Expansion-history entries copied. */
} datamunge_algorithms_BranchingWork;

/** @brief Tree, rounds and work. Release with datamunge_algorithms_BranchingTrace_free(). */
typedef struct datamunge_algorithms_BranchingTrace {
  datamunge_algorithms_DirectedArborescence tree; /**< Recovered tree or empty failure arrays. */
  datamunge_algorithms_BranchingPhase* phases;    /**< Rounds (NULL when not recorded). */
  size_t phase_count;                             /**< Number of rounds. */
  long double reduced_total;                      /**< Accumulated reduced baselines. */
  datamunge_algorithms_BranchingWork work;        /**< Counters. */
} datamunge_algorithms_BranchingTrace;

/** @brief Releases everything @p t owns and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BranchingTrace_free(datamunge_algorithms_BranchingTrace* t);

/** @brief Solves the minimum arborescence rooted at @p root.
 *  @param vertex_count Vertex count.
 *  @param directed_edges Directed edges (u -> v); may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param root Root vertex.
 *  @param options Caps.
 *  @param record Nonzero to retain round snapshots.
 *  @param out Receives the trace; release with datamunge_algorithms_BranchingTrace_free().
 *  @return DATAMUNGE_OK (also when no arborescence exists); DATAMUNGE_INVALID_ARGUMENT for a bad root,
 *          endpoint or nonfinite weight; DATAMUNGE_LENGTH_ERROR when a cap is exhausted;
 *          DATAMUNGE_OVERFLOW for nonfinite working costs or a total beyond double range;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chu_liu_edmonds_trace(
    size_t vertex_count, const datamunge_algorithms_WeightedEdge* directed_edges, size_t edge_count, size_t root,
    datamunge_algorithms_BranchingOptions options, int record, datamunge_algorithms_BranchingTrace* out);

/** @brief Cost-only form of datamunge_algorithms_chu_liu_edmonds_trace() without caps.
 *  @param vertex_count Vertex count.
 *  @param directed_edges Directed edges.
 *  @param edge_count Number of edges.
 *  @param root Root vertex.
 *  @param out Receives the result.
 *  @return As the trace call. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chu_liu_edmonds(
    size_t vertex_count, const datamunge_algorithms_WeightedEdge* directed_edges, size_t edge_count, size_t root,
    datamunge_algorithms_DirectedBranchingResult* out);

/** @brief Root 0 entering each of 1..k at @p entry_cost, plus the cycle 1 -> 2 -> ... -> k -> 1 at
 *         @p cycle_cost.
 *  @param cycle_vertices k (at least 2).
 *  @param cycle_cost Cycle arc cost.
 *  @param entry_cost Root arc cost.
 *  @param out Receives 2k library-allocated edges; release with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "rooted cycle: invalid size or nonfinite cost";
 *          DATAMUNGE_LENGTH_ERROR "rooted cycle: edge/vertex count exceeds capacity"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rooted_cycle_edges(size_t cycle_vertices, double cycle_cost,
                                                                         double entry_cost,
                                                                         datamunge_algorithms_WeightedEdge** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHU_LIU_EDMONDS_H */
