/** @file whale_optimization.h
 *  @brief Whale Optimization Algorithm (Mirjalili & Lewis, 2016): encircling prey, random search
 *         and a logarithmic bubble-net spiral toward the best whale, within box bounds.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1), uniform() for U(-1, 1) and uniform_u64() for the random
 *  whale index.
 *  C++: datamunge/optim/whale_optimization.hpp (WhaleOptimization) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_WHALE_OPTIMIZATION_H
#define DATAMUNGE_OPTIM_WHALE_OPTIMIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of WhaleOptimization (C++ WhaleOptimizationOptions). */
typedef struct datamunge_optim_WhaleOptimizationOptions {
  size_t population_size; /**< Whales, at least 2. Default 30. */
  double spiral_constant; /**< b: positive shape constant of the logarithmic spiral. Default 1.0. */
  size_t max_iterations;  /**< Maximum iterations. Default 500. */
  double tolerance;       /**< Stops after the best value improved by less than this for 20 consecutive
                               iterations. Default 1e-10. */
  uint64_t seed;          /**< MT19937-64 seed. Default 42. */
} datamunge_optim_WhaleOptimizationOptions;

/** @brief The documented defaults of datamunge_optim_WhaleOptimizationOptions. */
DATAMUNGE_C_API datamunge_optim_WhaleOptimizationOptions datamunge_optim_WhaleOptimizationOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds whale 0; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("WhaleOptimization::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: population_size must be at least 2", "...: spiral_constant must be positive");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_WhaleOptimization_optimize(
    const datamunge_optim_WhaleOptimizationOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower_bound, size_t lower_size, const double* upper_bound,
    size_t upper_size, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_WHALE_OPTIMIZATION_H */
