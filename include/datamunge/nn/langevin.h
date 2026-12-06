/** @file langevin.h
 *  @brief Advance stochastic-gradient Langevin dynamics. */
#ifndef DATAMUNGE_NN_LANGEVIN_H
#define DATAMUNGE_NN_LANGEVIN_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Advance stochastic-gradient Langevin dynamics.
 *  Inputs are matching floating tensors. RESULT receives position minus half the
 *  scaled gradient plus the innovation scaled by the square root of the step.
 *  @param backend Formula backend with position, gradient, and innovation in input order.
 *  @param step Finite positive step size.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // With a configured backend and its matching inputs:
 *  datamunge_nn_stochastic_gradient_langevin_step(&backend, .01);
 *  @endcode
 *  @par References
 *  - Welling and Teh (2011), Bayesian Learning via Stochastic Gradient Langevin Dynamics.
 *    https://icml.cc/2011/papers/398_icmlpaper.pdf
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_stochastic_gradient_langevin_step(
    const datamunge_nn_FormulaBackend* backend,
    double                             step);

DATAMUNGE_C_END
#endif
