/** @file cross_entropy_method.h
 *  @brief Cross-entropy method: diagonal Gaussian sampling refit to the elite fraction with
 * smoothing.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): normal() for N(0, 1); samples are ranked with a stable merge sort.
 *  C++: datamunge/optim/cross_entropy_method.hpp (CrossEntropyMethod) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_CROSS_ENTROPY_METHOD_H
#define DATAMUNGE_OPTIM_CROSS_ENTROPY_METHOD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of CrossEntropyMethod (C++ CrossEntropyMethodOptions). */
typedef struct datamunge_optim_CrossEntropyMethodOptions {
  size_t   population_size; /**< Samples per iteration, at least 4. Default 60. */
  double   elite_ratio;     /**< Elite fraction in (0, 1]. Default 0.2. */
  double   initial_std_dev; /**< Positive initial standard deviation. Default 1.0. */
  double   smoothing;       /**< Update smoothing in (0, 1]. Default 0.7. */
  size_t   max_iterations;  /**< Maximum iterations. Default 300. */
  double   tolerance;       /**< Stagnation and collapse threshold. Default 1e-10. */
  uint64_t seed;            /**< MT19937-64 seed. Default 42. */
} datamunge_optim_CrossEntropyMethodOptions;

/** @brief The documented defaults of datamunge_optim_CrossEntropyMethodOptions. */
DATAMUNGE_C_API datamunge_optim_CrossEntropyMethodOptions
datamunge_optim_CrossEntropyMethodOptions_default(void);

/** @brief Minimizes @p function within [lower_bound, upper_bound].
 *
 *  The clamped start seeds one member; @p coordinates receive the best point found.
 *  @param options Controls.  @param function Objective callbacks.
 *  @param coordinates Start (n values), overwritten with the best point.  @param n Dimension.
 *  @param lower_bound Lower bounds.  @param lower_size Their count (must be n).
 *  @param upper_bound Upper bounds.  @param upper_size Their count (must be n).
 *  @param value Receives the best value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT
 *          ("CrossEntropyMethod::optimize: coordinates must not be empty", "...: bound size must
 *          match coordinates size", "...: lower_bound must be < upper_bound in every dimension",
 *          "...: population_size must be at least 4", "...: elite_ratio must be in (0, 1]", "...:
 *          initial_std_dev must be positive", "...: smoothing must be in (0, 1]");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CrossEntropyMethod_optimize(
    const datamunge_optim_CrossEntropyMethodOptions* options,
    const datamunge_optim_ArbitraryFunction*         function,
    double*                                          coordinates,
    size_t                                           n,
    const double*                                    lower_bound,
    size_t                                           lower_size,
    const double*                                    upper_bound,
    size_t                                           upper_size,
    double*                                          value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_CROSS_ENTROPY_METHOD_H */
