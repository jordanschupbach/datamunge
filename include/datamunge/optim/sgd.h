/** @file sgd.h
 *  @brief Mini-batch stochastic gradient descent over C separable-objective callbacks.
 *
 *  C++: datamunge/optim/sgd.hpp (class SGD) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SGD_H
#define DATAMUNGE_OPTIM_SGD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief SGD controls (the C++ SGDOptions, same defaults). */
typedef struct datamunge_optim_SGDOptions {
  double step_size;   /**< Learning rate (C++ default 0.01). */
  size_t max_epochs;  /**< Maximum epochs (default 100). */
  size_t batch_size;  /**< Positive terms per averaged mini-batch (default 1). */
  double tolerance;   /**< Absolute full-objective change stop (default 1e-8). */
  int shuffle;        /**< Nonzero: reshuffle the term order before each epoch (default 1). */
  uint64_t seed;      /**< MT19937-64 seed of the shuffle (default 42). */
} datamunge_optim_SGDOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_SGDOptions datamunge_optim_SGDOptions_default(void);

/** @brief Runs SGD from @p coordinates, updating them in place.
 *
 *  Each epoch (optionally) shuffles the term indices (Fisher-Yates over
 *  datamunge_random_uniform_u64 on a MT19937-64 stream; the C++ std::shuffle draws differ),
 *  then steps along the mean gradient of each mini-batch; stops on a small absolute change of
 *  the full objective. Uses evaluate, num_functions and gradient_term.
 *  @param options Controls.  @param function The objective (callbacks used must be non-NULL).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SGD: batch_size must be positive",
 *          "SGD::optimize: function has zero terms");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_SGD_optimize(const datamunge_optim_SGDOptions* options,
    const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SGD_H */
