/** @file saga.h
 *  @brief SAGA (incremental aggregated gradient with a stored gradient table) over C separable-objective callbacks.
 *
 *  C++: datamunge/optim/saga.hpp (class SAGA) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SAGA_H
#define DATAMUNGE_OPTIM_SAGA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief SAGA controls (the C++ SAGAOptions, same defaults). */
typedef struct datamunge_optim_SAGAOptions {
  double step_size;       /**< Positive learning rate (C++ default 0.01). */
  size_t max_iterations;  /**< Maximum single-term updates (default 10000). */
  double tolerance;       /**< Non-negative value-change / estimator-norm stop (default 1e-8). */
  uint64_t seed;          /**< MT19937-64 seed of the term sampler (default 42). */
} datamunge_optim_SAGAOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_SAGAOptions datamunge_optim_SAGAOptions_default(void);

/** @brief Runs SAGA from @p coordinates, updating them in place.
 *
 *  Terms are drawn with datamunge_random_uniform_u64 on a MT19937-64 stream (the C++
 *  std::uniform_int_distribution draws differ). Every num_functions updates the full objective
 *  is checked. Uses evaluate, num_functions and gradient_term.
 *  @param options Controls.  @param function The objective (callbacks used must be non-NULL).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SAGA: step_size must be positive",
 *          "SAGA: tolerance must be non-negative",
 *          "SAGA: function has zero terms");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_SAGA_optimize(const datamunge_optim_SAGAOptions* options,
    const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SAGA_H */
