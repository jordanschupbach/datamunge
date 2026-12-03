/** @file stochastic_local_search.h
 *  @brief Box-constrained stochastic local search (hill climbing, Luus-Jaakola, (1+1) evolution
 *         strategy) and hybrid global searches that restart Solis-Wets descents (multistart,
 *         basin hopping, multi-level single linkage).
 *
 *  Proposals are drawn from MT19937-64 with the library samplers (random.h).
 *
 *  C++: datamunge/optim/stochastic_local_search.hpp wraps this API (StochasticLocalSearch,
 *  HybridRandomSearch).
 */
#ifndef DATAMUNGE_OPTIM_STOCHASTIC_LOCAL_SEARCH_H
#define DATAMUNGE_OPTIM_STOCHASTIC_LOCAL_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Proposal rule (C++ StochasticLocalMethod, same values). */
typedef enum datamunge_optim_StochasticLocalMethod {
  DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING = 0, /**< Fixed Gaussian scale. */
  DATAMUNGE_OPTIM_LOCAL_LUUS_JAAKOLA = 1,  /**< Uniform proposals in a contracting rectangle. */
  DATAMUNGE_OPTIM_LOCAL_ONE_PLUS_ONE = 2   /**< Gaussian mutation with the one-fifth success rule. */
} datamunge_optim_StochasticLocalMethod;

/** @brief Stochastic local search controls (C++ StochasticLocalOptions). */
typedef struct datamunge_optim_StochasticLocalOptions {
  size_t evaluations;                           /**< Positive budget including the start. Default 1000. */
  uint64_t seed;                                /**< MT19937-64 seed. Default 42. */
  datamunge_optim_StochasticLocalMethod method; /**< Proposal rule. Default hill climbing. */
  double initial_scale;                         /**< Scale in (0, 1]. Default 0.2. */
  size_t update_interval;                       /**< Trials between updates. Default 10. */
  double scale_factor;                          /**< Contraction factor in (0, 1). Default 0.85. */
} datamunge_optim_StochasticLocalOptions;

/** @brief Hybrid restart rule (C++ HybridSearchMethod, same values). */
typedef enum datamunge_optim_HybridSearchMethod {
  DATAMUNGE_OPTIM_HYBRID_MULTISTART = 0,    /**< Independent local solves from uniform seeds. */
  DATAMUNGE_OPTIM_HYBRID_BASIN_HOPPING = 1, /**< Perturbed restarts with Metropolis acceptance. */
  DATAMUNGE_OPTIM_HYBRID_MLSL = 2           /**< Multi-level single linkage. */
} datamunge_optim_HybridSearchMethod;

/** @brief Hybrid search controls (C++ HybridSearchOptions). */
typedef struct datamunge_optim_HybridSearchOptions {
  size_t evaluations;                        /**< Positive total budget. Default 1000. */
  uint64_t seed;                             /**< MT19937-64 seed. Default 42. */
  datamunge_optim_HybridSearchMethod method; /**< Restart rule. Default multistart. */
  size_t local_evaluations;                  /**< Positive cap per Solis-Wets solve. Default 64. */
  double local_step;                         /**< Solis-Wets initial step in (0, 1]. Default 0.15. */
  double hop_scale;                          /**< Basin-hopping scale in (0, 1]. Default 0.2. */
  double temperature;                        /**< Positive finite acceptance temperature. Default 1. */
  size_t sample_batch;                       /**< MLSL samples per level. Default 16. */
  double sample_fraction;                    /**< MLSL eligible fraction in (0, 1]. Default 0.25. */
  double linkage_scale;                      /**< MLSL radius multiplier. Default 1. */
} datamunge_optim_HybridSearchOptions;

/** @brief The documented defaults of datamunge_optim_StochasticLocalOptions. */
DATAMUNGE_C_API datamunge_optim_StochasticLocalOptions datamunge_optim_StochasticLocalOptions_default(void);

/** @brief The documented defaults of datamunge_optim_HybridSearchOptions. */
DATAMUNGE_C_API datamunge_optim_HybridSearchOptions datamunge_optim_HybridSearchOptions_default(void);

/** @brief Stochastic local search from the clamped start; keeps the earliest best point.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates n start values, overwritten with the best point on success.  @param n Their count.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.  @param upper_size Their count.
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (boxed-search errors, "Invalid stochastic local search
 *          controls"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_StochasticLocalSearch_optimize(
    const datamunge_optim_StochasticLocalOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

/** @brief Hybrid global search with Solis-Wets local descents; keeps the earliest best point seen.
 *  @param options Controls.  @param function Objective.
 *  @param coordinates n start values, overwritten with the best point on success.  @param n Their count.
 *  @param lower Lower bounds.  @param lower_size Their count.  @param upper Upper bounds.  @param upper_size Their count.
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (boxed-search errors, "Invalid hybrid random search
 *          controls"); DATAMUNGE_DOMAIN_ERROR; DATAMUNGE_NO_MEMORY; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_HybridRandomSearch_optimize(
    const datamunge_optim_HybridSearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_STOCHASTIC_LOCAL_SEARCH_H */
