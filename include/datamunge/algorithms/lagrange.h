/** @file lagrange.h
 *  @brief Direct original-order Lagrange interpolation with checked finite products and capture.
 *
 *  C++: datamunge/algorithms/lagrange.hpp wraps this API (datamunge::algorithms::
 *  lagrange_interpolate, lagrange_analyze, lagrange_trace).
 *
 *  Reference: J. L. Lagrange (1795), Lecons elementaires sur les mathematiques; see also
 *  J.-P. Berrut and L. N. Trefethen (2004), Barycentric Lagrange interpolation, SIAM Review 46(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_LAGRANGE_H
#define DATAMUNGE_ALGORITHMS_LAGRANGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Operation counts. */
typedef struct datamunge_algorithms_LagrangeWork {
  size_t terms;                /**< Final node terms. */
  size_t ratio_evaluations;    /**< Non-diagonal basis ratios. */
  size_t term_multiplications; /**< Term-by-ratio multiplications. */
  size_t sum_additions;        /**< Sequential additions. */
} datamunge_algorithms_LagrangeWork;

/** @brief Value and work. */
typedef struct datamunge_algorithms_LagrangeAnalysis {
  double value;                           /**< Sequential double evaluation. */
  datamunge_algorithms_LagrangeWork work; /**< Counters. */
} datamunge_algorithms_LagrangeAnalysis;

/** @brief One ratio multiplied into term j. */
typedef struct datamunge_algorithms_LagrangeFactor {
  size_t term_index;        /**< Term j. */
  size_t excluded_node;     /**< Factor k != j. */
  double ratio;             /**< (x - x_k) / (x_j - x_k). */
  double term_before;       /**< Product before. */
  double term_after;        /**< Product after. */
  bool widened_differences; /**< Whether long double differences were needed. */
} datamunge_algorithms_LagrangeFactor;

/** @brief One final contribution. */
typedef struct datamunge_algorithms_LagrangeTerm {
  size_t node;       /**< Term j. */
  double value;      /**< y_j-weighted product. */
  double sum_before; /**< Sum before. */
  double sum_after;  /**< Sum after. */
} datamunge_algorithms_LagrangeTerm;

/** @brief Complete evaluation. Release with datamunge_algorithms_LagrangeTrace_free(). */
typedef struct datamunge_algorithms_LagrangeTrace {
  double value;                                /**< Evaluation. */
  datamunge_algorithms_LagrangeWork work;      /**< Counters. */
  datamunge_algorithms_LagrangeFactor* factors; /**< n(n-1) factors, j then k order. */
  size_t factor_count;                         /**< Number of factors. */
  datamunge_algorithms_LagrangeTerm* terms;    /**< n terms. */
  size_t term_count;                           /**< Number of terms. */
  size_t captured_entries;                     /**< n (n + 2). */
} datamunge_algorithms_LagrangeTrace;

/** @brief Evaluates the interpolating polynomial through (xs, ys) at @p x.
 *  @param xs Finite distinct nodes.
 *  @param nx Number of nodes.
 *  @param ys Finite values.
 *  @param ny Number of values (must equal nx).
 *  @param x Finite query.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lagrange shape/query", "Lagrange finite data",
 *          "Lagrange duplicate node"); DATAMUNGE_OVERFLOW ("Lagrange nonfinite intermediate"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lagrange_analyze(const double* xs, size_t nx, const double* ys,
                                                                       size_t ny, double x,
                                                                       datamunge_algorithms_LagrangeAnalysis* out);

/** @brief Evaluation with every factor and term recorded.
 *  @param xs Finite distinct nodes.
 *  @param nx Number of nodes.
 *  @param ys Finite values.
 *  @param ny Number of values.
 *  @param x Finite query.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lagrange_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Lagrange trace quota")
 *          and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lagrange_trace(const double* xs, size_t nx, const double* ys,
                                                                     size_t ny, double x, size_t max_entries,
                                                                     datamunge_algorithms_LagrangeTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LagrangeTrace_free(datamunge_algorithms_LagrangeTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LAGRANGE_H */
