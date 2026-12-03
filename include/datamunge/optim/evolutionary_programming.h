/** @file evolutionary_programming.h
 *  @brief Boxed classical evolutionary programming: self-adaptive Gaussian mutations (lognormal
 *         per-axis scales) and stochastic survivor tournaments under an evaluation budget.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for the initial population, normal() for mutations and
 *  uniform_u64() for tournament opponents. Survivors are ordered by a stable merge sort (more
 *  wins first, then lower loss).
 *  C++: datamunge/optim/evolutionary_programming.hpp (EvolutionaryProgramming) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_EVOLUTIONARY_PROGRAMMING_H
#define DATAMUNGE_OPTIM_EVOLUTIONARY_PROGRAMMING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Budget, population and mutation settings (C++ EvolutionaryProgrammingOptions). */
typedef struct datamunge_optim_EvolutionaryProgrammingOptions {
  size_t   evaluations;   /**< Positive objective-call budget, including initialization. Default 1000. */
  uint64_t seed;          /**< MT19937-64 seed. Default 42. */
  size_t   population;    /**< Population count, at least two. Default 20. */
  size_t   opponents;     /**< Positive tournament comparisons per candidate. Default 10. */
  double   initial_scale; /**< Initial per-axis unit-box deviation in (0, 1]. Default 0.2. */
} datamunge_optim_EvolutionaryProgrammingOptions;

/** @brief The documented defaults of datamunge_optim_EvolutionaryProgrammingOptions. */
DATAMUNGE_C_API datamunge_optim_EvolutionaryProgrammingOptions datamunge_optim_EvolutionaryProgrammingOptions_default(
    void);

/** @brief Minimizes @p function over the box [lower, upper] within the evaluation budget.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates Start (n values; clamped into the box and evaluated first), overwritten
 *         with the earliest best point evaluated.  @param n Dimension.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.
 *  @param upper_size Their count.  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid
 *          evolutionary programming options"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires
 *          finite objective values"); DATAMUNGE_NO_MEMORY; or a callback's status
 *          (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EvolutionaryProgramming_optimize(
    const datamunge_optim_EvolutionaryProgrammingOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_EVOLUTIONARY_PROGRAMMING_H */
