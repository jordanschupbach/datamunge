/** @file linear_counterfactual.h
 *  @brief Weighted minimum-cost recourse within a box for a linear score.
 *  C++: linear_counterfactual.hpp. */
#ifndef DATAMUNGE_NN_LINEAR_COUNTERFACTUAL_H
#define DATAMUNGE_NN_LINEAR_COUNTERFACTUAL_H
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Find the minimum weighted squared change needed to reach a linear score.
 *  Uses scalar dual bisection with long double accumulation. Equal bounds fix a coordinate.
 *  @param input Array of count finite original coordinates within the box.
 *  @param weight Array of count finite linear score coefficients.
 *  @param cost Array of count finite positive squared-distance weights.
 *  @param lower Array of count finite lower bounds.
 *  @param upper Array of count finite upper bounds.
 *  @param count Positive number of coordinates.
 *  @param bias Finite score intercept.
 *  @param target Finite minimum desired score.
 *  @param output Array of count doubles, disjoint from the inputs. Written only when feasible.
 *  @param feasible Receives true when output reaches the target and false when the box cannot reach it.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error.
 *  @par Example
 *  @code
 *  double output;
 *  bool feasible;
 *  datamunge_nn_linear_counterfactual((double[]){0}, (double[]){1}, (double[]){1},
 *                                      (double[]){0}, (double[]){1}, 1, 0, .5, &output, &feasible);
 *  // feasible is true, output is 0.5.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_linear_counterfactual(
    const double* input, const double* weight, const double* cost, const double* lower,
    const double* upper, size_t count, double bias, double target, double* output, bool* feasible);

DATAMUNGE_C_END
#endif
