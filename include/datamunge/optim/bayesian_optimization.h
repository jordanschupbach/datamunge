/** @file bayesian_optimization.h
 *  @brief Bounded Bayesian optimization: refit a surrogate to every evaluation and evaluate the
 *         objective where its acquisition is largest (random candidates refined by compass search).
 *
 *  Uniform draws come from MT19937-64 seeded with the options' seed through the library
 *  uniform01() sampler (random.h).
 *  C++: datamunge/optim/bayesian_optimization.hpp (BayesianOptimization, BayesianSurrogate)
 *  wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_BAYESIAN_OPTIMIZATION_H
#define DATAMUNGE_OPTIM_BAYESIAN_OPTIMIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Surrogate model callbacks (C++ BayesianSurrogate). */
typedef struct datamunge_optim_BayesianSurrogate {
  void* self; /**< Passed to every callback. */
  /** @brief Fits the model to @p count observations: row-major @p count x @p dimension
   *         @p points and their @p values. The rows only grow between calls. */
  datamunge_status (
      *fit)(void* self, const double* points, size_t count, size_t dimension, const double* values);
  /** @brief Scores @p point (larger is more worth evaluating) given the best value so far. */
  datamunge_status (*acquisition)(
      void*         self,
      const double* point,
      size_t        dimension,
      double        incumbent,
      double*       value);
} datamunge_optim_BayesianSurrogate;

/** @brief Loop settings (C++ BayesianOptimizationOptions). */
typedef struct datamunge_optim_BayesianOptimizationOptions {
  size_t
      initial_samples; /**< Uniform design points before the first fit (0 acts as 1). Default 8. */
  size_t   max_iterations; /**< Surrogate-guided evaluations. Default 50. */
  uint64_t seed;           /**< MT19937-64 seed. Default 42. */
  size_t   candidates; /**< Random acquisition candidates per step (0 acts as 1). Default 128. */
  size_t   refine_iterations; /**< Compass-search step halvings per proposal. Default 20. */
} datamunge_optim_BayesianOptimizationOptions;

/** @brief The documented defaults of datamunge_optim_BayesianOptimizationOptions. */
DATAMUNGE_C_API datamunge_optim_BayesianOptimizationOptions
datamunge_optim_BayesianOptimizationOptions_default(void);

/** @brief Full history of a run (C++ BayesianOptimizationResult); arrays are library-allocated. */
typedef struct datamunge_optim_BayesianOptimizationResult {
  double* best_point;         /**< First point with the smallest value (dimension values). */
  size_t  dimension;          /**< Point dimension. */
  double  best_value;         /**< Its value. */
  double* points;             /**< Row-major count x dimension evaluated points, in order. */
  double* values;             /**< count objective values. */
  double* best_values;        /**< count running minima. */
  size_t  count;              /**< Evaluations. */
  double* acquisition_values; /**< Winning acquisition per guided step. */
  size_t  acquisition_count;  /**< Guided steps. */
} datamunge_optim_BayesianOptimizationResult;

/** @brief Releases the arrays of @p result (NULL is ignored) and empties it. */
DATAMUNGE_C_API void datamunge_optim_BayesianOptimizationResult_free(
    datamunge_optim_BayesianOptimizationResult* result);

/** @brief Runs the loop on [lower, upper] and returns the full history.
 *  @param options Settings.  @param function Objective.  @param lower Lower bounds.
 *  @param lower_size Dimension.  @param upper Upper bounds.  @param upper_size Their count.
 *  @param surrogate Model callbacks.  @param result Receives the history; free with
 *         datamunge_optim_BayesianOptimizationResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BayesianOptimization: bounds must be
 * non-empty and match", "BayesianOptimization: invalid bounds"); DATAMUNGE_NO_MEMORY; or a
 *          callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_BayesianOptimization_run(
    const datamunge_optim_BayesianOptimizationOptions* options,
    const datamunge_optim_ArbitraryFunction*           function,
    const double*                                      lower,
    size_t                                             lower_size,
    const double*                                      upper,
    size_t                                             upper_size,
    const datamunge_optim_BayesianSurrogate*           surrogate,
    datamunge_optim_BayesianOptimizationResult*        result);

/** @brief Runs the loop and writes the best point to @p coordinates (only on success).
 *  @param coordinates n values; their count must match the bounds.  @param value Receives the
 *         best value.  Other parameters as datamunge_optim_BayesianOptimization_run().
 *  @return As datamunge_optim_BayesianOptimization_run(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("BayesianOptimization: bounds must match coordinates"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_BayesianOptimization_optimize(
    const datamunge_optim_BayesianOptimizationOptions* options,
    const datamunge_optim_ArbitraryFunction*           function,
    double*                                            coordinates,
    size_t                                             n,
    const double*                                      lower,
    size_t                                             lower_size,
    const double*                                      upper,
    size_t                                             upper_size,
    const datamunge_optim_BayesianSurrogate*           surrogate,
    double*                                            value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_BAYESIAN_OPTIMIZATION_H */
