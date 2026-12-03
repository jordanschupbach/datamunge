/** @file nearest_neighbor_tsp.h
 *  @brief Greedy nearest-neighbour tours on complete distance matrices, with work counts,
 *         candidate/choice/edge histories and a bounded enumeration reference.
 *
 *  Matrices are given as n row pointers with their widths so that a ragged input reports
 *  "square matrix required"; every row must have width n, every weight must be finite and
 *  nonnegative, and start must be valid when n > 0 (an empty matrix ignores start). Tour costs
 *  are sequential left-to-right double sums including the closing edge.
 *
 *  C++: datamunge/algorithms/nearest_neighbor_tsp.hpp wraps this API.
 *
 *  Reference: D. J. Rosenkrantz, R. E. Stearns and P. M. Lewis II (1977), An analysis of
 *  several heuristics for the traveling salesman problem, SIAM J. Comput. 6, 563-581.
 */
#ifndef DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_TSP_H
#define DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_TSP_H

#include <datamunge/algorithms/tour_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Greedy tour plus candidate-scan and summation work counts. Release with
 *         datamunge_algorithms_TourResult_free(&a.result). */
typedef struct datamunge_algorithms_NearestTSPAnalysis {
  datamunge_algorithms_TourResult result; /**< Closed greedy tour and its sequential cost. */
  size_t candidate_checks;                /**< Visited-ID tests, n*(n-1). */
  size_t distance_comparisons;            /**< Strict distance comparisons among eligible candidates. */
  size_t edges_summed;                    /**< Tour edges summed, n for nonempty input. */
} datamunge_algorithms_NearestTSPAnalysis;

/** @brief One eligible candidate inspected during a greedy step. */
typedef struct datamunge_algorithms_NearestTSPTrial {
  size_t from;      /**< Current city. */
  size_t candidate; /**< Unvisited city being inspected. */
  double distance;  /**< Edge weight from -> candidate. */
  bool first;       /**< First eligible candidate (no comparison made). */
  bool improved;    /**< Strict improvement or first-candidate initialization. */
} datamunge_algorithms_NearestTSPTrial;

/** @brief The chosen next city and its span of trials. */
typedef struct datamunge_algorithms_NearestTSPChoice {
  size_t from;        /**< Departure city. */
  size_t to;          /**< Nearest eligible city, smallest ID on ties. */
  double distance;    /**< Selected edge weight. */
  size_t first_trial; /**< Index of the first trial of this step. */
  size_t trial_count; /**< Eligible candidates examined. */
} datamunge_algorithms_NearestTSPChoice;

/** @brief One edge of the final sequential cost sum. */
typedef struct datamunge_algorithms_NearestTSPEdge {
  size_t from;       /**< Previous tour city. */
  size_t to;         /**< Next tour city (the start for the closing edge). */
  double distance;   /**< Edge weight. */
  double cumulative; /**< Running total after this edge. */
} datamunge_algorithms_NearestTSPEdge;

/** @brief Library-owned input copy and greedy/summation history. Release with
 *         datamunge_algorithms_NearestTSPTrace_free(). */
typedef struct datamunge_algorithms_NearestTSPTrace {
  double* input;      /**< Row-major n x n copy of the distance matrix (NULL when n = 0). */
  size_t input_size;  /**< n, the input matrix order. */
  size_t start;       /**< Original start (ignored for an empty matrix). */
  datamunge_algorithms_NearestTSPAnalysis analysis; /**< Greedy tour, cost and work. */
  datamunge_algorithms_NearestTSPTrial* trials;     /**< Eligible candidate observations. */
  size_t trial_count;                               /**< Number of trials. */
  datamunge_algorithms_NearestTSPChoice* choices;   /**< Selected city at each step. */
  size_t choice_count;                              /**< Number of choices. */
  datamunge_algorithms_NearestTSPEdge* edges;       /**< Final cost accumulation records. */
  size_t edge_count;                                /**< Number of edge records. */
  size_t captured_entries; /**< Admitted logical history units: start, n rows, n*n weights,
                                tour IDs, trials, choices and edge records. */
} datamunge_algorithms_NearestTSPTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NearestTSPTrace_free(datamunge_algorithms_NearestTSPTrace* t);

/** @brief Greedily visits the closest unvisited city (ascending-ID scan, strict improvement)
 *         and returns to the start.
 *  @param rows n row pointers (may be NULL when n is 0).
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start Start city (ignored when n is 0).
 *  @param out Receives the closed tour and cost; empty with cost 0 for n = 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nearest TSP: square matrix required",
 *          "nearest TSP: finite nonnegative distances required", "nearest TSP: invalid start");
 *          DATAMUNGE_LENGTH_ERROR ("nearest TSP: matrix/scan geometry overflow");
 *          DATAMUNGE_OVERFLOW ("nearest TSP: nonfinite accumulated cost"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_tsp(const double* const* rows,
                                                                           const size_t* widths, size_t n,
                                                                           size_t start,
                                                                           datamunge_algorithms_TourResult* out);

/** @brief The greedy tour with its scan/summation work counts.
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start Start city.
 *  @param out Receives the analysis.
 *  @return As datamunge_algorithms_nearest_neighbor_tsp(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_tsp_analyze(
    const double* const* rows, const size_t* widths, size_t n, size_t start,
    datamunge_algorithms_NearestTSPAnalysis* out);

/** @brief The greedy tour with the full candidate/choice/edge history, admitted against a quota
 *         of logical units before each record (no partial trace is returned).
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start Start city.
 *  @param max_entries Capture cap; 0 disables it.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_nearest_neighbor_tsp(), plus DATAMUNGE_LENGTH_ERROR
 *          ("nearest TSP: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_tsp_trace(
    const double* const* rows, const size_t* widths, size_t n, size_t start, size_t max_entries,
    datamunge_algorithms_NearestTSPTrace* out);

/** @brief Enumerates every anchored tour (remaining IDs in lexicographic permutation order) and
 *         keeps the first strict cost minimum; overflowing sums count as +inf.
 *  @param rows n row pointers.
 *  @param widths The n row widths.
 *  @param n Number of rows.
 *  @param start Start city.
 *  @param max_vertices Vertex cap; 0 disables it.
 *  @param out Receives the best tour; empty with cost 0 for n = 0.
 *  @return DATAMUNGE_OK; the validation errors of datamunge_algorithms_nearest_neighbor_tsp();
 *          DATAMUNGE_LENGTH_ERROR ("enumerate_tsp: vertex cap exceeded"); DATAMUNGE_OVERFLOW
 *          ("enumerate_tsp: every tour sum overflowed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_enumerate_tsp(const double* const* rows, const size_t* widths,
                                                                    size_t n, size_t start, size_t max_vertices,
                                                                    datamunge_algorithms_TourResult* out);

/** @brief The three-city greedy trap: rows (0,1,2), (1,0,M), (1,1,0).
 *  @param expensive M, finite and at least 2.
 *  @param out Receives the row-major 3 x 3 matrix.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nearest_neighbor_tsp_adversary: finite
 *          M>=2 required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_tsp_adversary(double expensive,
                                                                                     double out[9]);

/** @brief The planar fixture (0,0),(4,0),(4,3),(0,3),(1,1),(3,2).
 *  @param xy Receives the six points as interleaved (x, y). */
DATAMUNGE_C_API void datamunge_algorithms_nearest_neighbor_tsp_demo_points(double xy[12]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_TSP_H */
