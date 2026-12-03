/** @file firefly_algorithm.h
 *  @brief Firefly algorithm (Yang 2008): attraction toward brighter fireflies plus decaying random
 * steps.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1).
 *  C++: datamunge/optim/firefly_algorithm.hpp (FireflyAlgorithm) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_FIREFLY_ALGORITHM_H
#define DATAMUNGE_OPTIM_FIREFLY_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of FireflyAlgorithm (C++ FireflyAlgorithmOptions). */
typedef struct datamunge_optim_FireflyAlgorithmOptions {
  size_t   population_size;        /**< Fireflies, at least 2. Default 30. */
  double   attractiveness_at_zero; /**< Positive attractiveness at distance 0. Default 1.0. */
  double   light_absorption;       /**< Non-negative absorption coefficient. Default 1.0. */
  double   randomization_step;     /**< Non-negative random step. Default 0.2. */
  double   randomization_decay;    /**< Per-iteration step decay in (0, 1]. Default 0.97. */
  size_t   max_iterations;         /**< Maximum iterations. Default 300. */
  double   tolerance;              /**< Stagnation threshold (20 iterations). Default 1e-10. */
  uint64_t seed;                   /**< MT19937-64 seed. Default 42. */
} datamunge_optim_FireflyAlgorithmOptions;

/** @brief The documented defaults of datamunge_optim_FireflyAlgorithmOptions. */
DATAMUNGE_C_API datamunge_optim_FireflyAlgorithmOptions
datamunge_optim_FireflyAlgorithmOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("FireflyAlgorithm::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: population_size must be at least 2", "...: attractiveness_at_zero must be
 *          positive", "...: light_absorption must be non-negative", "...: randomization_step must
 *          be non-negative", "...: randomization_decay must be in (0, 1]");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_FireflyAlgorithm_optimize(
    const datamunge_optim_FireflyAlgorithmOptions* options,
    const datamunge_optim_ArbitraryFunction*       function,
    double*                                        coordinates,
    size_t                                         n,
    const double*                                  lower_bound,
    size_t                                         lower_size,
    const double*                                  upper_bound,
    size_t                                         upper_size,
    double*                                        value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_FIREFLY_ALGORITHM_H */
