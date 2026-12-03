/** @file monotone_cubic.h
 *  @brief Fritsch-Carlson monotone cubic Hermite interpolation with sequential, sign-correct
 *         slope limiting and per-interval limiter records.
 *
 *  Stateless kernels: datamunge_algorithms_monotone_cubic_prepare() computes the shared node
 *  tangents once; datamunge_algorithms_monotone_cubic_evaluate() evaluates with them.
 *
 *  C++: datamunge/algorithms/monotone_cubic.hpp wraps this API (MonotoneCubic,
 *  monotone_cubic_interpolate).
 *
 *  Reference: Fritsch and Carlson (1980), Monotone piecewise cubic interpolation, SIAM J.
 *  Numer. Anal. 17(2), 238-246.
 */
#ifndef DATAMUNGE_ALGORITHMS_MONOTONE_CUBIC_H
#define DATAMUNGE_ALGORITHMS_MONOTONE_CUBIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Limiter record of one interval. */
typedef struct datamunge_algorithms_MonotoneCubicDecision {
  size_t interval;    /**< Interval index. */
  double secant;      /**< Ordinate difference over width. */
  double left_before; /**< Left tangent before limiting. */
  double right_before; /**< Right tangent before limiting. */
  bool flat;          /**< Secant exactly zero. */
  bool left_clamped;  /**< Wrong-sign left tangent zeroed. */
  bool right_clamped; /**< Wrong-sign right tangent zeroed. */
  bool scaled;        /**< Normalized pair radially scaled to radius 3. */
  double left_after;  /**< Left tangent after limiting. */
  double right_after; /**< Right tangent after limiting. */
} datamunge_algorithms_MonotoneCubicDecision;

/** @brief Validates the nodes and computes limited tangents.
 *  @param xs Strictly increasing finite abscissae.
 *  @param x_count Number of abscissae n (at least 2).
 *  @param ys Finite ordinates.
 *  @param y_count Number of ordinates (must equal n).
 *  @param max_nodes Node cap; zero disables it.
 *  @param tangents Buffer of n tangents.
 *  @param decisions Buffer of n-1 records (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MonotoneCubic: need equal arrays with at least two
 *          nodes", "MonotoneCubic: finite, strictly ordered nodes required"); DATAMUNGE_LENGTH_ERROR
 *          ("MonotoneCubic: node cap exceeded"); DATAMUNGE_OVERFLOW ("MonotoneCubic: unrepresentable width
 *          or secant"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_monotone_cubic_prepare(
    const double* xs, size_t x_count, const double* ys, size_t y_count, size_t max_nodes, double* tangents,
    datamunge_algorithms_MonotoneCubicDecision* decisions);

/** @brief Evaluates the prepared cubic (clamped to the end ordinates outside the nodes).
 *  @param xs Prepared abscissae.
 *  @param ys Prepared ordinates.
 *  @param tangents Prepared tangents.
 *  @param n Node count (at least 2).
 *  @param x Finite query.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MonotoneCubic::evaluate: finite query required");
 *          DATAMUNGE_OVERFLOW ("MonotoneCubic: result overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_monotone_cubic_evaluate(const double* xs, const double* ys,
                                                                              const double* tangents, size_t n,
                                                                              double x, double* out);

/** @brief One-shot prepare (no node cap) and evaluate.
 *  @param xs Abscissae.  @param x_count Their count.  @param ys Ordinates.  @param y_count Their count.
 *  @param x Query.  @param out Receives the value.
 *  @return As prepare() and evaluate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_monotone_cubic_interpolate(const double* xs, size_t x_count,
                                                                                 const double* ys, size_t y_count,
                                                                                 double x, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MONOTONE_CUBIC_H */
