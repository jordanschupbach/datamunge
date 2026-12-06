/** @file linear_prototypes.h
 *  @brief Fit box-constrained linear score prototypes by projected ascent. */
#ifndef DATAMUNGE_NN_LINEAR_PROTOTYPES_H
#define DATAMUNGE_NN_LINEAR_PROTOTYPES_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Fit box-constrained linear score prototypes by projected ascent.
 *  RESULT receives a prototype for each row, starting from 0.5 at every coordinate.
 *  @param backend Formula backend with a nonempty floating [classes, pixels] input.
 *  @param penalty Positive finite quadratic penalty.
 *  @param steps Number of projected steps, which can be zero.
 *  @param rate Finite positive rate with rate times penalty less than two.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // With a configured backend and its matching inputs:
 *  datamunge_nn_fit_linear_prototypes(&backend, 1.0, 5, .1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_fit_linear_prototypes(
    const datamunge_nn_FormulaBackend* backend,
    double                             penalty,
    int                                steps,
    double                             rate);

DATAMUNGE_C_END
#endif
