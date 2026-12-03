/** @file hermite.h
 *  @brief Checked piecewise cubic Hermite interpolation with an arithmetic trace.
 *
 *  C++: datamunge/algorithms/hermite.hpp wraps this API (hermite_interpolate, hermite_evaluate,
 *  hermite_evaluate_many).
 */
#ifndef DATAMUNGE_ALGORITHMS_HERMITE_H
#define DATAMUNGE_ALGORITHMS_HERMITE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Arithmetic trace of one Hermite evaluation. */
typedef struct datamunge_algorithms_HermiteEvaluation {
  size_t interval;  /**< Selected zero-based left interval index. */
  double x;         /**< The finite query, not clamped. */
  double width;     /**< Positive finite endpoint difference. */
  double t;         /**< Normalized coordinate (x - x0) / width, possibly outside [0, 1]. */
  double t2;        /**< t * t. */
  double t3;        /**< t2 * t. */
  double basis[4];  /**< h00, h10, h01, h11. */
  double terms[4];  /**< The four width-scaled weighted contributions. */
  double value;     /**< Sequential sum of the terms. */
  int extrapolated; /**< Nonzero when the query lies strictly outside the node range. */
} datamunge_algorithms_HermiteEvaluation;

/** @brief Evaluates the cubic Hermite spline through (xs, ys) with derivatives @p slopes at @p x.
 *
 *  Queries outside the nodes extrapolate the first or last segment.
 *  @param xs Strictly increasing finite nodes (at least 2).
 *  @param ys Finite values.
 *  @param slopes Finite derivatives.
 *  @param n Length of xs, ys and slopes.
 *  @param ys_size Length of @p ys (must be n).
 *  @param slopes_size Length of @p slopes (must be n).
 *  @param x Finite query.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hermite shape mismatch", "Hermite finite inputs
 *          required", "Hermite nodes must strictly increase", "Hermite query must be finite");
 *          DATAMUNGE_OVERFLOW ("Hermite width overflow", "Hermite evaluation overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hermite_evaluate(const double* xs, const double* ys,
                                                                       const double* slopes, size_t n, size_t ys_size,
                                                                       size_t slopes_size, double x,
                                                                       datamunge_algorithms_HermiteEvaluation* out);

/** @brief Evaluates many queries after validating the nodes and every query.
 *  @param xs Nodes.
 *  @param ys Values.
 *  @param slopes Derivatives.
 *  @param n Length of @p xs.
 *  @param ys_size Length of @p ys.
 *  @param slopes_size Length of @p slopes.
 *  @param queries Finite queries.
 *  @param query_count Number of queries.
 *  @param max_queries Query cap (0 disables it).
 *  @param out Caller buffer of @p query_count values.
 *  @return As datamunge_algorithms_hermite_evaluate(), plus DATAMUNGE_LENGTH_ERROR ("Hermite
 *          complete query limit") when the cap is exceeded. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hermite_evaluate_many(const double* xs, const double* ys,
                                                                            const double* slopes, size_t n,
                                                                            size_t ys_size, size_t slopes_size,
                                                                            const double* queries, size_t query_count,
                                                                            size_t max_queries, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HERMITE_H */
