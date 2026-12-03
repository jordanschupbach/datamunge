/** @file neville.h
 *  @brief Neville's polynomial interpolation in caller node order with in-place update traces,
 *         a long-double fallback for nonfinite double intermediates, and prefix studies.
 *
 *  C++: datamunge/algorithms/neville.hpp wraps this API (neville_interpolate, neville_analyze,
 *  neville_trace, neville_cosine_study, neville_zero_sample_study).
 *
 *  Reference: Neville (1934), Iterative interpolation, J. Indian Math. Soc. 20, 87-120.
 */
#ifndef DATAMUNGE_ALGORITHMS_NEVILLE_H
#define DATAMUNGE_ALGORITHMS_NEVILLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result and work. */
typedef struct datamunge_algorithms_NevilleAnalysis {
  double value;           /**< Final value (0 for empty input). */
  size_t nodes;           /**< Node count. */
  size_t updates;         /**< n(n-1)/2 recurrence updates. */
  size_t widened_updates; /**< Updates that used the long-double fallback. */
} datamunge_algorithms_NevilleAnalysis;

/** @brief One in-place update. */
typedef struct datamunge_algorithms_NevilleStep {
  size_t degree;       /**< Degree of the combined interpolant. */
  size_t first;        /**< Start index j - degree. */
  size_t last;         /**< End index j. */
  double right_before; /**< Old p[j]. */
  double left_before;  /**< Old p[j-1]. */
  double value;        /**< New p[j]. */
  bool widened;        /**< Long-double fallback used. */
} datamunge_algorithms_NevilleStep;

/** @brief Complete history. Release with datamunge_algorithms_NevilleTrace_free(). */
typedef struct datamunge_algorithms_NevilleTrace {
  datamunge_algorithms_NevilleAnalysis analysis; /**< Result. */
  datamunge_algorithms_NevilleStep* steps;       /**< analysis.updates steps. */
  double* final_working;                         /**< Final n-slot working vector. */
  size_t captured_entries;                       /**< 1 + 3n + updates. */
} datamunge_algorithms_NevilleTrace;

/** @brief Prefix study (at most 7 nodes). */
typedef struct datamunge_algorithms_NevilleStudy {
  size_t node_count;            /**< Nodes n. */
  double xs[7];                 /**< Nodes. */
  double ys[7];                 /**< Samples. */
  double query;                 /**< Common query. */
  double truth;                 /**< Analytic value. */
  size_t prefix_count;          /**< n - 1 prefixes (sizes 2..n). */
  double degrees[6];            /**< Prefix degrees. */
  double estimates[6];          /**< Prefix values. */
  double absolute_errors[6];    /**< |estimate - truth|. */
  double successive_changes[6]; /**< |estimate - previous| (first 0). */
} datamunge_algorithms_NevilleStudy;

/** @brief Evaluates the interpolant at @p x.
 *  @param xs Distinct finite nodes.  @param x_count Count.  @param ys Finite values.  @param y_count Count.
 *  @param x Finite query.  @param max_nodes Node cap; zero disables it.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Neville: matched shape and finite query required",
 *          "Neville: finite samples required", "Neville: duplicate nodes"); DATAMUNGE_LENGTH_ERROR ("Neville:
 *          count overflow", "Neville: complete node policy"); DATAMUNGE_OVERFLOW ("Neville: nonfinite update");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_neville_analyze(const double* xs, size_t x_count, const double* ys,
                                                                      size_t y_count, double x, size_t max_nodes,
                                                                      datamunge_algorithms_NevilleAnalysis* out);

/** @brief Evaluates with every update.
 *  @param xs Nodes.  @param x_count Count.  @param ys Values.  @param y_count Count.  @param x Query.
 *  @param max_nodes Node cap; zero disables it.  @param max_trace_entries History cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_neville_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Neville: complete capture policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_neville_trace(const double* xs, size_t x_count, const double* ys,
                                                                    size_t y_count, double x, size_t max_nodes,
                                                                    size_t max_trace_entries,
                                                                    datamunge_algorithms_NevilleTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NevilleTrace_free(datamunge_algorithms_NevilleTrace* trace);

/** @brief Prefixes of cos on nodes 0, 0.5, ..., 3 at query 1.25.
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK or an evaluation status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_neville_cosine_study(datamunge_algorithms_NevilleStudy* out);

/** @brief Prefixes of zero samples on nodes 0, 1, 2 at 0.5, against x(x-1)(x-2) = 0.375.
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK or an evaluation status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_neville_zero_sample_study(datamunge_algorithms_NevilleStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEVILLE_H */
