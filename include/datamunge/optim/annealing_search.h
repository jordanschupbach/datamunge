/** @file annealing_search.h
 *  @brief Budgeted continuous annealing in the unit box: geometric cooling with reheating and
 *         restarts, stochastic tunneling, Tsallis (generalized) annealing and very fast simulated
 *         annealing (VFSA) with sensitivity-based reannealing.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h, variates.h): uniform01() for restarts, VFSA steps and acceptance tests, normal()
 *  for Gaussian proposals and chi_squared_variate() for the Tsallis visiting radius.
 *  C++: datamunge/optim/annealing_search.hpp (AnnealingSearch) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ANNEALING_SEARCH_H
#define DATAMUNGE_OPTIM_ANNEALING_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Visiting and acceptance rule (C++ AnnealingMethod, same values). */
typedef enum datamunge_optim_AnnealingMethod {
  DATAMUNGE_OPTIM_ANNEALING_REHEATING = 0, /**< Geometric cooling, stagnation reheats, restarts. */
  DATAMUNGE_OPTIM_ANNEALING_TUNNELING = 1, /**< Metropolis acceptance on a tunneling transform. */
  DATAMUNGE_OPTIM_ANNEALING_TSALLIS   = 2, /**< Heavy-tailed visiting and q-acceptance. */
  DATAMUNGE_OPTIM_ANNEALING_VFSA      = 3  /**< Very fast coordinate cooling with reannealing. */
} datamunge_optim_AnnealingMethod;

/** @brief Run controls (C++ AnnealingSearchOptions). */
typedef struct datamunge_optim_AnnealingSearchOptions {
  size_t   evaluations; /**< Positive objective-call count including starts and probes. Default 1000. */
  uint64_t seed;        /**< MT19937-64 seed. Default 42. */
  datamunge_optim_AnnealingMethod method; /**< Rule. Default reheating. */
  double temperature;        /**< Positive finite initial temperature. Default 1. */
  double proposal_scale;     /**< Initial unit-box proposal scale in (0, 1]. Default 0.2. */
  double cooling;            /**< Geometric multiplier in (0, 1]. Default 0.98. */
  size_t patience;           /**< Non-record trials before reheating, at least one. Default 64. */
  size_t restart_every;      /**< Reheats per uniform restart; zero disables. Default 3. */
  double tunneling_strength; /**< Positive finite tunneling coefficient. Default 1. */
  double visiting_q;         /**< Tsallis visiting index in (1, 3). Default 2.3. */
  double acceptance_q;       /**< Finite Tsallis acceptance index below one. Default -5. */
  double vfsa_cooling;       /**< Positive finite VFSA cooling coefficient. Default 0.4. */
  size_t reanneal_every;     /**< VFSA proposals between sensitivity probes; zero disables. Default 32. */
  double probe_distance;     /**< Unit-box probe size in (0, 1]. Default 0.001. */
} datamunge_optim_AnnealingSearchOptions;

/** @brief The documented defaults of datamunge_optim_AnnealingSearchOptions. */
DATAMUNGE_C_API datamunge_optim_AnnealingSearchOptions datamunge_optim_AnnealingSearchOptions_default(void);

/** @brief Minimizes @p function over the box [lower, upper] within the evaluation budget.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates Start (n values; clamped and evaluated first), overwritten with the
 *         earliest best point evaluated.  @param n Dimension.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.
 *  @param upper_size Their count.  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid annealing
 *          temperature or proposal scale", "Invalid annealing method or controls");
 *          DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AnnealingSearch_optimize(
    const datamunge_optim_AnnealingSearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ANNEALING_SEARCH_H */
