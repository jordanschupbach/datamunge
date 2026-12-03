/** @file grey_wolf_optimizer.h
 *  @brief Grey wolf optimizer (alpha/beta/delta leader pull) over a C objective callback.
 *
 *  C++: datamunge/optim/grey_wolf_optimizer.hpp (class GreyWolfOptimizer) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_GREY_WOLF_OPTIMIZER_H
#define DATAMUNGE_OPTIM_GREY_WOLF_OPTIMIZER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief GreyWolfOptimizer controls (the C++ GreyWolfOptimizerOptions, same defaults). */
typedef struct datamunge_optim_GreyWolfOptimizerOptions {
  size_t population_size;  /**< Wolves, at least 4 (C++ default 30). */
  size_t max_iterations;   /**< Maximum iterations (default 500). */
  double tolerance;        /**< Best-value change counted as stagnation (default 1e-10). */
  uint64_t seed;           /**< MT19937-64 seed (default 42). */
} datamunge_optim_GreyWolfOptimizerOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_GreyWolfOptimizerOptions datamunge_optim_GreyWolfOptimizerOptions_default(void);

/** @brief Minimizes @p function over the box [lower_bound, upper_bound].
 *
 *  Uniform draws come from datamunge_random_uniform01 on a MT19937-64 stream (the C++
 *  std::uniform_real_distribution draws differ). Stops after more than 20 consecutive
 *  stagnant iterations.
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Initial guess (clamped into the box and used as member 0); on success
 *         overwritten with the best point found.  @param n Dimension.
 *  @param lower_bound Lower box ends.  @param lower_size Their count (must be @p n).
 *  @param upper_bound Upper box ends.  @param upper_size Their count (must be @p n).
 *  @param value Receives the best objective value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GreyWolfOptimizer::optimize: coordinates must not be empty",
 *          "GreyWolfOptimizer::optimize: bound size must match coordinates size",
 *          "GreyWolfOptimizer::optimize: lower_bound must be < upper_bound in every dimension",
 *          "GreyWolfOptimizer::optimize: population_size must be at least 4");
 *          DATAMUNGE_NO_MEMORY; or the callback's failure (coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_GreyWolfOptimizer_optimize(const datamunge_optim_GreyWolfOptimizerOptions* options,
    const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n, const double* lower_bound,
    size_t lower_size, const double* upper_bound, size_t upper_size, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GREY_WOLF_OPTIMIZER_H */
