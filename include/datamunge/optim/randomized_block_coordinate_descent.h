/** @file randomized_block_coordinate_descent.h
 *  @brief Randomized block coordinate descent with Armijo backtracking over C gradient callbacks.
 *
 *  C++: datamunge/optim/randomized_block_coordinate_descent.hpp (class RandomizedBlockCoordinateDescent) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_RANDOMIZED_BLOCK_COORDINATE_DESCENT_H
#define DATAMUNGE_OPTIM_RANDOMIZED_BLOCK_COORDINATE_DESCENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief RandomizedBlockCoordinateDescent controls (the C++ RandomizedBlockCoordinateDescentOptions, same defaults). */
typedef struct datamunge_optim_RandomizedBlockCoordinateDescentOptions {
  size_t block_size;              /**< Positive coordinates per block (C++ default 1). */
  double step_size;               /**< Positive initial block step (default 1.0). */
  size_t max_iterations;          /**< Maximum epochs (default 1000). */
  double tolerance;               /**< Non-negative block/full gradient-norm stop (default 1e-8). */
  double armijo_c1;               /**< Sufficient-decrease fraction in (0, 1) (default 1e-4). */
  double backtracking_factor;     /**< Step multiplier in (0, 1) (default 0.5). */
  size_t max_line_search_trials;  /**< Trials per block (default 30). */
  uint64_t seed;                  /**< MT19937-64 seed of the coordinate shuffle (default 42). */
} datamunge_optim_RandomizedBlockCoordinateDescentOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_RandomizedBlockCoordinateDescentOptions datamunge_optim_RandomizedBlockCoordinateDescentOptions_default(void);

/** @brief Runs RandomizedBlockCoordinateDescent from @p coordinates, updating them in place.
 *
 *  Each epoch shuffles the coordinates (Fisher-Yates over datamunge_random_uniform_u64 on a
 *  MT19937-64 stream; the C++ std::shuffle draws differ), then updates one block at a time
 *  from a fresh full gradient with Armijo backtracking.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RandomizedBlockCoordinateDescent: block_size must be positive",
 *          "RandomizedBlockCoordinateDescent: step_size must be positive",
 *          "RandomizedBlockCoordinateDescent: tolerance must be non-negative",
 *          "RandomizedBlockCoordinateDescent: armijo_c1 must be in (0, 1)",
 *          "RandomizedBlockCoordinateDescent: backtracking_factor must be in (0, 1)");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_RandomizedBlockCoordinateDescent_optimize(const datamunge_optim_RandomizedBlockCoordinateDescentOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_RANDOMIZED_BLOCK_COORDINATE_DESCENT_H */
