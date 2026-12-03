/** @file svrg.h
 *  @brief Stochastic variance-reduced gradient over C separable-objective callbacks.
 *
 *  C++: datamunge/optim/svrg.hpp (class SVRG) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SVRG_H
#define DATAMUNGE_OPTIM_SVRG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief SVRG controls (the C++ SVRGOptions, same defaults). */
typedef struct datamunge_optim_SVRGOptions {
  double step_size;         /**< Positive learning rate (C++ default 0.01). */
  size_t max_epochs;        /**< Maximum outer epochs (default 100). */
  size_t inner_iterations;  /**< Inner updates per epoch; zero uses num_functions (default 0). */
  double tolerance;         /**< Non-negative full-objective change stop (default 1e-8). */
  uint64_t seed;            /**< MT19937-64 seed of the term sampler (default 42). */
} datamunge_optim_SVRGOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_SVRGOptions datamunge_optim_SVRGOptions_default(void);

/** @brief Runs SVRG from @p coordinates, updating them in place.
 *
 *  Each epoch takes a snapshot with its mean full gradient, then makes variance-reduced single
 *  term steps (terms drawn with datamunge_random_uniform_u64 on a MT19937-64 stream; the C++
 *  std::uniform_int_distribution draws differ). Uses all four callbacks.
 *  @param options Controls.  @param function The objective (callbacks used must be non-NULL).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SVRG: step_size must be positive",
 *          "SVRG: tolerance must be non-negative",
 *          "SVRG: function has zero terms");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_SVRG_optimize(const datamunge_optim_SVRGOptions* options,
    const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SVRG_H */
