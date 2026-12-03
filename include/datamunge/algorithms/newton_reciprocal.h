/** @file newton_reciprocal.h
 *  @brief Newton-Raphson reciprocal iteration x' = x (2 - d x) in binary64, with separately
 *         evaluated fused residuals 1 - d x.
 *
 *  C++: datamunge/algorithms/newton_reciprocal.hpp wraps this API (newton_reciprocal_step,
 *  newton_reciprocal_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_NEWTON_RECIPROCAL_H
#define DATAMUNGE_ALGORITHMS_NEWTON_RECIPROCAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One update with its rounded operands. */
typedef struct datamunge_algorithms_NewtonReciprocalStep {
  double before;          /**< x before. */
  double product;         /**< d * x. */
  double factor;          /**< 2 - product. */
  double after;           /**< x * factor. */
  double residual_before; /**< fma(-d, before, 1). */
  double residual_after;  /**< fma(-d, after, 1). */
} datamunge_algorithms_NewtonReciprocalStep;

/** @brief One update.
 *  @param denominator Finite positive d.  @param reciprocal Finite x.  @param out Receives the step.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reciprocal Newton: positive finite denominator and finite
 *          seed required"); DATAMUNGE_OVERFLOW ("reciprocal Newton: nonfinite update"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_reciprocal_step(
    double denominator, double reciprocal, datamunge_algorithms_NewtonReciprocalStep* out);

/** @brief Validates a trace request and computes the initial residual.
 *  @param denominator d.  @param seed Initial x.  @param updates Requested updates.
 *  @param max_entries History cap (4 + updates); zero disables it.
 *  @param initial_residual Receives fma(-d, seed, 1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reciprocal Newton: complete input domain");
 *          DATAMUNGE_LENGTH_ERROR ("reciprocal Newton: complete history geometry/quota"); DATAMUNGE_OVERFLOW
 *          ("reciprocal Newton: initial diagnostic overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_reciprocal_trace_check(double denominator, double seed,
                                                                                   size_t updates, size_t max_entries,
                                                                                   double* initial_residual);

/** @brief Runs @p updates sequential updates.
 *  @param denominator d.  @param seed Initial x.  @param updates Requested updates.
 *  @param max_entries History cap; zero disables it.
 *  @param steps Buffer of @p updates steps.  @param final_value Receives the final x.
 *  @param initial_residual Receives fma(-d, seed, 1).
 *  @return As trace_check() and step(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_reciprocal_trace(
    double denominator, double seed, size_t updates, size_t max_entries,
    datamunge_algorithms_NewtonReciprocalStep* steps, double* final_value, double* initial_residual);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEWTON_RECIPROCAL_H */
