/** @file cma_es.h
 *  @brief Covariance matrix adaptation evolution strategy (CMA-ES): the unbounded native
 *         optimizer and the budgeted boxed variants (separable sep-CMA-ES, IPOP and BIPOP restarts).
 *
 *  Draws come from MT19937-64 through the library samplers (random.h): normal() for offspring,
 *  uniform01() for restart centers and BIPOP regimes, raw next_u64() words for restart seeds.
 *  Offspring are ranked by a stable merge sort of their losses.
 *  C++: datamunge/optim/cma_es.hpp (CMAES) and cma_es_variants.hpp (CMASearch) wrap this API.
 */
#ifndef DATAMUNGE_OPTIM_CMA_ES_H
#define DATAMUNGE_OPTIM_CMA_ES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief CMA-ES controls (C++ CMAESOptions). */
typedef struct datamunge_optim_CMAESOptions {
  size_t   population_size;   /**< Offspring per generation; zero selects 4 + floor(3 ln n). Default 0. */
  double   initial_step_size; /**< Positive initial step size sigma. Default 0.5. */
  size_t   max_generations;   /**< Maximum generations. Default 500. */
  double   tolerance;         /**< Stop when sigma times the largest axis is at most this. Default 1e-8. */
  uint64_t seed;              /**< MT19937-64 seed. Default 42. */
} datamunge_optim_CMAESOptions;

/** @brief Covariance and restart variant (C++ CMASearchMethod, same values). */
typedef enum datamunge_optim_CMASearchMethod {
  DATAMUNGE_OPTIM_CMA_SEPARABLE = 0, /**< One diagonal-covariance search with scaled learning rates. */
  DATAMUNGE_OPTIM_CMA_IPOP      = 1, /**< Dense restarts with doubled populations. */
  DATAMUNGE_OPTIM_CMA_BIPOP     = 2  /**< Alternating large and small dense restart regimes. */
} datamunge_optim_CMASearchMethod;

/** @brief Boxed CMA search controls (C++ CMASearchOptions). */
typedef struct datamunge_optim_CMASearchOptions {
  size_t   evaluations; /**< Positive objective-call budget, including restart starts. Default 1000. */
  uint64_t seed;        /**< MT19937-64 seed for restart seeds and centers. Default 42. */
  datamunge_optim_CMASearchMethod method; /**< Variant. Default separable. */
  size_t population;              /**< At least two, or zero for the dimension default. Default 0. */
  double initial_scale;           /**< Initial deviation in box widths, in (0, 1]. Default 0.25. */
  double tolerance;               /**< Nonnegative finite dense restart scale threshold. Default 1e-10. */
  size_t generations_per_restart; /**< Maximum generations per dense restart. Default 30. */
} datamunge_optim_CMASearchOptions;

/** @brief The documented defaults of datamunge_optim_CMAESOptions. */
DATAMUNGE_C_API datamunge_optim_CMAESOptions datamunge_optim_CMAESOptions_default(void);

/** @brief The documented defaults of datamunge_optim_CMASearchOptions. */
DATAMUNGE_C_API datamunge_optim_CMASearchOptions datamunge_optim_CMASearchOptions_default(void);

/** @brief Unbounded CMA-ES from @p coordinates (the objective's values are used unchecked).
 *  @param coordinates Start (n values), overwritten with the earliest best point on success
 *         (n == 0 only evaluates the empty point).  @param value Receives its loss.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CMAES: initial_step_size must be positive",
 *          "CMAES: tolerance must be non-negative", "CMAES: population_size must be at least 2");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CMAES_optimize(const datamunge_optim_CMAESOptions* options,
                                                                const datamunge_optim_ArbitraryFunction* function,
                                                                double* coordinates, size_t n, double* value);

/** @brief Budgeted CMA search in the box [lower, upper] (unit-box coordinates, projected
 *         proposals, restarts from uniform centers).
 *  @param coordinates Start (clamped), overwritten with the earliest best point evaluated.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid CMA search
 *          controls"); DATAMUNGE_LENGTH_ERROR ("Dense covariance size overflows");
 *          DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CMASearch_optimize(
    const datamunge_optim_CMASearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_CMA_ES_H */
