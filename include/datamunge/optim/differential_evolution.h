/** @file differential_evolution.h
 *  @brief Differential evolution (Storn and Price 1997): box-constrained differential mutation,
 *         binomial/exponential crossover and greedy trial replacement.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1) and uniform_u64() for dimension and population indices.
 *  C++: datamunge/optim/differential_evolution.hpp (DifferentialEvolution) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_H
#define DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of DifferentialEvolution (C++ DEOptions). */
typedef struct datamunge_optim_DEOptions {
  size_t         population_size;     /**< Population size. Default 50. */
  size_t         max_generations;     /**< Maximum generations. Default 500. */
  double         differential_weight; /**< Mutation scale F. Default 0.8. */
  double         crossover_rate;      /**< Crossover probability CR. Default 0.9. */
  datamunge_text mutation_strategy;   /**< rand1, best1, current_to_best1 or rand2. Default "rand1". */
  datamunge_text crossover_strategy;  /**< binomial or exponential. Default "binomial". */
  double         tolerance;           /**< Stagnation threshold (more than 20 generations). Default 1e-10. */
  uint64_t       seed;                /**< MT19937-64 seed. Default 42. */
} datamunge_optim_DEOptions;

/** @brief The documented defaults of datamunge_optim_DEOptions (strategies point at static text). */
DATAMUNGE_C_API datamunge_optim_DEOptions datamunge_optim_DEOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds population member 0; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("DifferentialEvolution::optimize: coordinates must not be empty", "...: bound size
 *          must match coordinates size", "...: lower_bound must be < upper_bound in every
 *          dimension", "...: unknown mutation_strategy '<name>'", "...: crossover_strategy must be
 *          'binomial' or 'exponential'", "...: population_size too small for the chosen
 *          mutation_strategy"); DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are
 *          then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_DifferentialEvolution_optimize(
    const datamunge_optim_DEOptions*         options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_DIFFERENTIAL_EVOLUTION_H */
