/** @file acor.h
 *  @brief Ant Colony Optimization for continuous domains (ACOR, Socha and Dorigo 2008):
 *         a ranked solution archive sampled through a Gaussian kernel mixture.
 *
 *  Draws come from MT19937-64 seeded with the options' seed, through the library samplers
 *  (random.h). C++: datamunge/optim/acor.hpp (ACOR) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ACOR_H
#define DATAMUNGE_OPTIM_ACOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of ACOR (C++ ACOROptions). */
typedef struct datamunge_optim_ACOROptions {
  size_t   archive_size;          /**< k: solutions kept in the archive, at least 2. Default 50. */
  size_t   samples_per_iteration; /**< m: new ants per iteration, at least 1. Default 40. */
  double   locality; /**< q > 0: smaller concentrates sampling on top ranks. Default 0.5. */
  double   convergence_speed; /**< xi > 0: larger widens the kernels. Default 0.85. */
  size_t   max_iterations;    /**< Maximum iterations. Default 500. */
  double   tolerance;         /**< Stagnation threshold (20 iterations). Default 1e-10. */
  uint64_t seed;              /**< MT19937-64 seed. Default 42. */
} datamunge_optim_ACOROptions;

/** @brief The documented defaults of datamunge_optim_ACOROptions. */
DATAMUNGE_C_API datamunge_optim_ACOROptions datamunge_optim_ACOROptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one archive member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ACOR::optimize: coordinates must not be
 *          empty", "...: bound size must match coordinates size", "...: lower_bound must be <
 *          upper_bound in every dimension", "...: archive_size must be at least 2",
 *          "...: samples_per_iteration must be at least 1", "...: locality must be positive",
 *          "...: convergence_speed must be positive"); DATAMUNGE_NO_MEMORY; or a callback's status.
 */
DATAMUNGE_C_API datamunge_status datamunge_optim_ACOR_optimize(
    const datamunge_optim_ACOROptions*       options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ACOR_H */
