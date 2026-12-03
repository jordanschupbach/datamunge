/** @file adaptive_differential_evolution.h
 *  @brief Self-adaptive differential evolution under an exact objective-call budget: jDE, SaDE,
 *         JADE, SHADE and L-SHADE (linear population size reduction).
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h, distributions.h): uniform01() for positions, control refreshes, crossover tests,
 *  SaDE strategy roulette (cumulative weights) and SHADE elite fractions; uniform_u64() for
 *  donors, memories, elites and archive drops; normal() for scale and crossover draws; Cauchy
 *  scales by cauchy_quantile() of a uniform. Ranks use a stable merge sort.
 *  C++: datamunge/optim/adaptive_differential_evolution.hpp (AdaptiveDifferentialEvolution) wraps
 *  this API.
 */
#ifndef DATAMUNGE_OPTIM_ADAPTIVE_DIFFERENTIAL_EVOLUTION_H
#define DATAMUNGE_OPTIM_ADAPTIVE_DIFFERENTIAL_EVOLUTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Adaptation policy (C++ AdaptiveDEMethod, same values). */
typedef enum datamunge_optim_AdaptiveDEMethod {
  DATAMUNGE_OPTIM_ADE_JDE    = 0, /**< Inherited controls refreshed with probability 0.1. */
  DATAMUNGE_OPTIM_ADE_SADE   = 1, /**< Adaptive choice among four strategies. */
  DATAMUNGE_OPTIM_ADE_JADE   = 2, /**< Current-to-pbest with archive and smoothed statistics. */
  DATAMUNGE_OPTIM_ADE_SHADE  = 3, /**< Success-history memories. */
  DATAMUNGE_OPTIM_ADE_LSHADE = 4  /**< SHADE with linear population size reduction. */
} datamunge_optim_AdaptiveDEMethod;

/** @brief Run controls (C++ AdaptiveDEOptions). */
typedef struct datamunge_optim_AdaptiveDEOptions {
  size_t   evaluations; /**< Positive objective-call count. Default 1000. */
  uint64_t seed;        /**< MT19937-64 seed. Default 42. */
  datamunge_optim_AdaptiveDEMethod method; /**< Policy. Default jDE. */
  size_t population;         /**< Initial members, at least six. Default 24. */
  double pbest_fraction;     /**< JADE / L-SHADE elite fraction in (0, 1]. Default 0.2. */
  double jade_learning;      /**< JADE smoothing weight in (0, 1]. Default 0.1. */
  size_t learning_period;    /**< Positive SaDE window in generations. Default 20. */
  size_t history_size;       /**< Positive SHADE / L-SHADE memory slots. Default 6. */
  size_t minimum_population; /**< L-SHADE endpoint in [4, population]. Default 4. */
  int    archive;            /**< Keep replaced parents for current-to-pbest mutation. Default 1. */
} datamunge_optim_AdaptiveDEOptions;

/** @brief The documented defaults of datamunge_optim_AdaptiveDEOptions. */
DATAMUNGE_C_API datamunge_optim_AdaptiveDEOptions datamunge_optim_AdaptiveDEOptions_default(void);

/** @brief Minimizes @p function over the box [lower, upper] within the evaluation budget.
 *  @param coordinates Start (clamped and evaluated first), overwritten with the earliest best
 *         point evaluated.  @param value Receives the best loss.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid adaptive
 *          differential evolution controls"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires
 *          finite objective values"); DATAMUNGE_NO_MEMORY; or a callback's status
 *          (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AdaptiveDifferentialEvolution_optimize(
    const datamunge_optim_AdaptiveDEOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ADAPTIVE_DIFFERENTIAL_EVOLUTION_H */
