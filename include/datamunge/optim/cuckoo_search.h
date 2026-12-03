/** @file cuckoo_search.h
 *  @brief Cuckoo search (Yang and Deb 2009): Levy flights (Mantegna) and nest abandonment.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for U(0, 1), 0 + sd * normal() for N(0, sd) and uniform_u64() for nest
 * indices. C++: datamunge/optim/cuckoo_search.hpp (CuckooSearch) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_CUCKOO_SEARCH_H
#define DATAMUNGE_OPTIM_CUCKOO_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of CuckooSearch (C++ CuckooSearchOptions). */
typedef struct datamunge_optim_CuckooSearchOptions {
  size_t   population_size; /**< Nests, at least 2. Default 25. */
  double   discovery_rate;  /**< Abandonment probability in [0, 1]. Default 0.4. */
  double   levy_beta;       /**< Levy stability index in (0, 2]. Default 1.5. */
  double   step_scale;      /**< Positive Levy step scale. Default 0.01. */
  size_t   max_iterations;  /**< Maximum iterations. Default 500. */
  double   tolerance;       /**< Stagnation threshold (20 iterations). Default 1e-10. */
  uint64_t seed;            /**< MT19937-64 seed. Default 42. */
} datamunge_optim_CuckooSearchOptions;

/** @brief The documented defaults of datamunge_optim_CuckooSearchOptions. */
DATAMUNGE_C_API datamunge_optim_CuckooSearchOptions
datamunge_optim_CuckooSearchOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("CuckooSearch::optimize: coordinates must not be empty", "...: bound size must match
 *          coordinates size", "...: lower_bound must be < upper_bound in every dimension", "...:
 *          population_size must be at least 2", "...: discovery_rate must be in [0, 1]", "...:
 *          levy_beta must be in (0, 2]", "...: step_scale must be positive");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CuckooSearch_optimize(
    const datamunge_optim_CuckooSearchOptions* options,
    const datamunge_optim_ArbitraryFunction*   function,
    double*                                    coordinates,
    size_t                                     n,
    const double*                              lower_bound,
    size_t                                     lower_size,
    const double*                              upper_bound,
    size_t                                     upper_size,
    double*                                    value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_CUCKOO_SEARCH_H */
