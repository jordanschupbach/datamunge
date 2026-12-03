/** @file nearest_neighbor_interpolation.h
 *  @brief Piecewise-constant nearest-sample interpolation over sorted nodes with binary-search
 *         traces (ties choose the lower sample), plus the sin(x) + 0.3x demonstration study.
 *
 *  Routes: 0 empty input (value 0), 1 at or below the first node, 2 at or above the last node,
 *  3 interior binary search.
 *
 *  C++: datamunge/algorithms/nearest_neighbor_interpolation.hpp wraps this API
 *  (NearestNeighborInterpolant, nearest_neighbor_interpolate, nearest_neighbor_demo,
 *  nearest_neighbor_demo_study).
 */
#ifndef DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One binary-search comparison. */
typedef struct datamunge_algorithms_NearestNeighborStep {
  size_t lo;       /**< Inclusive lower index before the comparison. */
  size_t hi;       /**< Inclusive upper index before the comparison. */
  size_t mid;      /**< Floor midpoint. */
  double abscissa; /**< xs[mid]. */
  bool go_right;   /**< xs[mid] < query. */
} datamunge_algorithms_NearestNeighborStep;

/** @brief One query's decisions (at most 64 search steps, inline). */
typedef struct datamunge_algorithms_NearestNeighborTrace {
  double query;                /**< The query. */
  double value;                /**< Selected ordinate. */
  size_t selected;             /**< Selected sample index. */
  unsigned route;              /**< Route 0..3. */
  size_t endpoint_tests;       /**< Comparisons with the end nodes. */
  long double left_distance;   /**< Distance to the lower bracketing node. */
  long double right_distance;  /**< Distance to the upper bracketing node. */
  datamunge_algorithms_NearestNeighborStep steps[64]; /**< Search iterations. */
  size_t step_count;           /**< Number of iterations. */
  size_t captured_entries;     /**< 2n + 2 plus one per step. */
} datamunge_algorithms_NearestNeighborTrace;

/** @brief Validates the nodes.
 *  @param xs Abscissae.  @param x_count Their count.  @param ys Ordinates.  @param y_count Their count.
 *  @param max_nodes Node cap; zero disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nearest neighbor: node shapes differ", "nearest neighbor:
 *          finite strictly ordered nodes required"); DATAMUNGE_LENGTH_ERROR ("nearest neighbor: node cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_validate(const double* xs, size_t x_count,
                                                                                const double* ys, size_t y_count,
                                                                                size_t max_nodes);

/** @brief Evaluates validated nodes at @p x.
 *  @param xs Abscissae.  @param ys Ordinates.  @param n Node count.  @param x Finite query.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nearest neighbor: finite query required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_evaluate(const double* xs, const double* ys,
                                                                                size_t n, double x, double* out);

/** @brief Evaluates with the decision history.
 *  @param xs Abscissae.  @param ys Ordinates.  @param n Node count.  @param x Finite query.
 *  @param max_entries Capture cap; zero disables it.
 *  @param out Receives the trace.
 *  @return As evaluate(), plus DATAMUNGE_LENGTH_ERROR ("nearest neighbor: capture geometry overflow",
 *          "nearest neighbor: capture quota exceeded", "nearest neighbor: search capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_trace(
    const double* xs, const double* ys, size_t n, double x, size_t max_entries,
    datamunge_algorithms_NearestNeighborTrace* out);

/** @brief One-shot validate (no cap) and evaluate.
 *  @param xs Abscissae.  @param x_count Count.  @param ys Ordinates.  @param y_count Count.
 *  @param x Query.  @param out Receives the value.
 *  @return As validate() and evaluate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_interpolate(const double* xs, size_t x_count,
                                                                                   const double* ys, size_t y_count,
                                                                                   double x, double* out);

/** @brief The nine demonstration samples x = 0.8 i, y = sin(x) + 0.3 x.
 *  @param xs Buffer of 9 abscissae.  @param ys Buffer of 9 ordinates. */
DATAMUNGE_C_API void datamunge_algorithms_nearest_neighbor_demo(double xs[9], double ys[9]);

/** @brief Validates study sizes.
 *  @param nodes Sample nodes in [2, 1000000].  @param intervals Grid intervals in [1, 1000000].
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nearest_neighbor_demo_study: at least two nodes and one
 *          interval required"); DATAMUNGE_LENGTH_ERROR ("nearest_neighbor_demo_study: count cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_demo_study_check(size_t nodes, size_t intervals);

/** @brief Uniform-grid error study of sin(x) + 0.3x on [0, 6.4].
 *  @param nodes Sample nodes.  @param intervals Grid intervals.
 *  @param xs Buffer of nodes abscissae.  @param ys Buffer of nodes ordinates.
 *  @param queries Buffer of intervals+1 queries.  @param truth Buffer of intervals+1 reference values.
 *  @param values Buffer of intervals+1 interpolated values.  @param absolute_error Buffer of intervals+1 errors.
 *  @param max_grid_error Receives the maximum error.  @param error_reference Receives 1.3 h / 2.
 *  @return As datamunge_algorithms_nearest_neighbor_demo_study_check(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nearest_neighbor_demo_study(
    size_t nodes, size_t intervals, double* xs, double* ys, double* queries, double* truth, double* values,
    double* absolute_error, double* max_grid_error, double* error_reference);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEAREST_NEIGHBOR_INTERPOLATION_H */
