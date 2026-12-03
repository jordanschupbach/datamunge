/** @file christofides.h
 *  @brief Christofides metric-TSP approximation with exact bitmask matching, metric checks and
 *         planar distance builders.
 *
 *  Distance matrices are passed as n row pointers plus their widths, which must all equal n;
 *  entries must be finite and nonnegative. The kernel builds a Kruskal MST over the upper
 *  triangle sorted by (weight, u, v), matches the odd-degree tree vertices exactly with a
 *  2^k dynamic program (k at most 22), walks a Hierholzer Euler circuit and shortcuts repeated
 *  vertices. Costs accumulate in long double and are checked before narrowing to double.
 *
 *  C++: datamunge/algorithms/christofides.hpp wraps this API.
 *
 *  Reference: N. Christofides (1976), Worst-case analysis of a new heuristic for the
 *  travelling salesman problem, Report 388, GSIA, Carnegie Mellon University.
 */
#ifndef DATAMUNGE_ALGORITHMS_CHRISTOFIDES_H
#define DATAMUNGE_ALGORITHMS_CHRISTOFIDES_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/algorithms/tour_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Exact-matching odd-set cap and allocated-table cap. */
typedef struct datamunge_algorithms_ChristofidesOptions {
  size_t max_odd_vertices;    /**< Inclusive odd-vertex cap, at most 22 (C++ default 22). */
  size_t max_matching_states; /**< Maximum 2^k table entries; zero is unlimited. */
} datamunge_algorithms_ChristofidesOptions;

/** @brief Actual operation and storage counts of one run. */
typedef struct datamunge_algorithms_ChristofidesWork {
  size_t input_entries;          /**< Validated matrix entries, n*n. */
  size_t complete_edges;         /**< Materialized upper-triangle edges, n(n-1)/2. */
  size_t kruskal_candidates;     /**< Sorted edges inspected before the tree was complete. */
  size_t matching_table_entries; /**< Allocated table slots, 2^k for nonempty input. */
  size_t matching_masks;         /**< Nonempty even masks evaluated. */
  size_t matching_candidates;    /**< Candidate partner relaxations. */
  size_t euler_edge_visits;      /**< Multigraph edges consumed. */
  size_t shortcut_vertices;      /**< Euler positions inspected. */
} datamunge_algorithms_ChristofidesWork;

/** @brief Library-owned result and stage records. Release with
 *         datamunge_algorithms_ChristofidesTrace_free(). */
typedef struct datamunge_algorithms_ChristofidesTrace {
  datamunge_algorithms_TourResult result;      /**< Closed tour and its cost. */
  datamunge_algorithms_WeightedEdge* tree;     /**< Selected upper-triangle MST edges. */
  size_t tree_count;                           /**< Number of tree edges. */
  size_t* odd_vertices;                        /**< Odd-degree tree vertices, ascending. */
  size_t odd_count;                            /**< Number of odd vertices. */
  datamunge_algorithms_WeightedEdge* matching; /**< Minimum-cost perfect matching on the odd set. */
  size_t matching_count;                       /**< Number of matching edges. */
  size_t* euler_vertices;                      /**< Closed Euler vertex walk. */
  size_t euler_vertex_count;                   /**< Number of walk vertices. */
  size_t* euler_edge_ids;                      /**< Edge identity of each consecutive walk pair. */
  size_t euler_edge_id_count;                  /**< Number of edge identities. */
  size_t* kept_positions;                      /**< Euler positions kept as first visits. */
  size_t kept_position_count;                  /**< Number of kept positions. */
  long double tree_cost;                       /**< Accumulated tree weights. */
  long double matching_cost;                   /**< Accumulated matching weights. */
  long double euler_cost;                      /**< Directed input costs along the Euler walk. */
  datamunge_algorithms_ChristofidesWork work;  /**< Operation/storage counts. */
} datamunge_algorithms_ChristofidesTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ChristofidesTrace_free(datamunge_algorithms_ChristofidesTrace* t);

/** @brief Whether a validated matrix has a near-zero diagonal, is symmetric and satisfies the
 *         triangle inequality within @p tolerance (long double comparisons).
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param tolerance Finite nonnegative slack.
 *  @param out Receives the verdict.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TSP: distance matrix must be square",
 *          "TSP: invalid distance", "TSP: invalid metric tolerance"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_is_tsp_metric(const double* const* rows, const size_t* widths,
                                                                    size_t n, double tolerance, bool* out);

/** @brief Symmetric planar Euclidean distance matrix (long double hypot, checked narrowing).
 *  @param points n interleaved (x, y) coordinates.
 *  @param n Number of points.
 *  @param out Caller buffer of n*n doubles, filled row-major.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TSP: nonfinite coordinate");
 *          DATAMUNGE_OVERFLOW ("TSP: cost exceeds double range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euclidean_tsp_distances(const double* points, size_t n,
                                                                              double* out);

/** @brief Hub-and-leaves distance matrix: zero diagonal, @p spoke between the hub 0 and each
 *         leaf, @p rim between distinct leaves.
 *  @param leaves Number of leaves.
 *  @param spoke Hub-leaf cost.
 *  @param rim Leaf-leaf cost.
 *  @param out Receives (leaves+1)^2 row-major doubles; release with datamunge_free().
 *  @param out_n Receives leaves + 1.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("TSP: invalid hub/leaf cost");
 *          DATAMUNGE_LENGTH_ERROR ("TSP: hub vertex count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hub_tsp_distances(size_t leaves, double spoke, double rim,
                                                                        double** out, size_t* out_n);

/** @brief Christofides tour from @p start (empty tour with cost 0 for n = 0).
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start First/last vertex.
 *  @param options Odd-set and table caps.
 *  @param out Receives the closed tour and its checked cost.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (matrix messages as above, "Christofides:
 *          odd cap must be at most 22", "Christofides: start outside matrix", "Christofides:
 *          odd vertices exceed exact matching cap"); DATAMUNGE_LENGTH_ERROR ("Christofides:
 *          input count overflow", "Christofides: edge count overflow", "Christofides: matching
 *          table cap exceeded"); DATAMUNGE_OVERFLOW ("Christofides: accumulated cost overflow",
 *          "Christofides: counter overflow", "TSP: cost exceeds double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_christofides_tsp(const double* const* rows, const size_t* widths,
                                                                       size_t n, size_t start,
                                                                       datamunge_algorithms_ChristofidesOptions options,
                                                                       datamunge_algorithms_TourResult* out);

/** @brief The same run, retaining every stage record.
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start First/last vertex.
 *  @param options Odd-set and table caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_christofides_tsp(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_christofides_trace(
    const double* const* rows, const size_t* widths, size_t n, size_t start,
    datamunge_algorithms_ChristofidesOptions options, datamunge_algorithms_ChristofidesTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHRISTOFIDES_H */
