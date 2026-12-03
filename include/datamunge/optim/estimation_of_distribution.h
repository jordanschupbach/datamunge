/** @file estimation_of_distribution.h
 *  @brief Gaussian estimation of distribution algorithm (EMNA): full-covariance refit to the
 * selected fraction.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): normal() for N(0, 1); samples are ranked with a stable merge sort.
 *  C++: datamunge/optim/estimation_of_distribution.hpp (EstimationOfDistribution) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ESTIMATION_OF_DISTRIBUTION_H
#define DATAMUNGE_OPTIM_ESTIMATION_OF_DISTRIBUTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of EstimationOfDistribution (C++ EstimationOfDistributionOptions). */
typedef struct datamunge_optim_EstimationOfDistributionOptions {
  size_t   population_size;           /**< Samples per generation, at least 4. Default 60. */
  double   selection_ratio;           /**< Selected fraction in (0, 1]. Default 0.5. */
  double   initial_std_dev;           /**< Positive initial standard deviation. Default 1.0. */
  double   covariance_regularization; /**< Non-negative diagonal ridge. Default 1e-9. */
  size_t   max_generations;           /**< Maximum generations. Default 300. */
  double   tolerance;                 /**< Stagnation and collapse threshold. Default 1e-10. */
  uint64_t seed;                      /**< MT19937-64 seed. Default 42. */
} datamunge_optim_EstimationOfDistributionOptions;

/** @brief The documented defaults of datamunge_optim_EstimationOfDistributionOptions. */
DATAMUNGE_C_API datamunge_optim_EstimationOfDistributionOptions
datamunge_optim_EstimationOfDistributionOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("EstimationOfDistribution::optimize: coordinates must not be empty", "...: bound size
 *          must match coordinates size", "...: lower_bound must be < upper_bound in every
 *          dimension", "...: population_size must be at least 4", "...: selection_ratio must be in
 *          (0, 1]", "...: initial_std_dev must be positive", "...: covariance_regularization must
 *          be non-negative");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EstimationOfDistribution_optimize(
    const datamunge_optim_EstimationOfDistributionOptions* options,
    const datamunge_optim_ArbitraryFunction*               function,
    double*                                                coordinates,
    size_t                                                 n,
    const double*                                          lower_bound,
    size_t                                                 lower_size,
    const double*                                          upper_bound,
    size_t                                                 upper_size,
    double*                                                value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ESTIMATION_OF_DISTRIBUTION_H */
