/** @file evolution_strategy.h
 *  @brief (mu, lambda) and (mu + lambda) evolution strategies with one self-adapted step size per
 * individual.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1), normal() for N(0, 1) and uniform_u64() for parent indices;
 * selection uses a stable merge sort. C++: datamunge/optim/evolution_strategy.hpp
 * (EvolutionStrategy) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_EVOLUTION_STRATEGY_H
#define DATAMUNGE_OPTIM_EVOLUTION_STRATEGY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of EvolutionStrategy (C++ EvolutionStrategyOptions). */
typedef struct datamunge_optim_EvolutionStrategyOptions {
  size_t         mu;                /**< Parents, at least 1. Default 15. */
  size_t         offspring_size;    /**< Offspring per generation, at least mu. Default 100. */
  datamunge_text strategy;          /**< "comma" or "plus" selection. Default "comma". */
  double         initial_step_size; /**< Positive initial step size. Default 0.5. */
  size_t         max_generations;   /**< Maximum generations. Default 300. */
  double         tolerance;         /**< Stagnation threshold (20 generations). Default 1e-10. */
  uint64_t       seed;              /**< MT19937-64 seed. Default 42. */
} datamunge_optim_EvolutionStrategyOptions;

/** @brief The documented defaults of datamunge_optim_EvolutionStrategyOptions (text fields point at
 * static strings). */
DATAMUNGE_C_API datamunge_optim_EvolutionStrategyOptions
datamunge_optim_EvolutionStrategyOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("EvolutionStrategy::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: mu must be at least 1", "...: offspring_size must be at least mu", "...: strategy
 *          must be 'comma' or 'plus'", "...: initial_step_size must be positive");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EvolutionStrategy_optimize(
    const datamunge_optim_EvolutionStrategyOptions* options,
    const datamunge_optim_ArbitraryFunction*        function,
    double*                                         coordinates,
    size_t                                          n,
    const double*                                   lower_bound,
    size_t                                          lower_size,
    const double*                                   upper_bound,
    size_t                                          upper_size,
    double*                                         value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_EVOLUTION_STRATEGY_H */
