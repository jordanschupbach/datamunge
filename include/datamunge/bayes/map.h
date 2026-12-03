/** @file map.h
 *  @brief Maximum a posteriori estimation: maximises a log posterior by running L-BFGS
 *         (optim/lbfgs.h) on its negation.
 *
 *  C++: datamunge/bayes/map.hpp (MAP, MAPOptions) wraps this API.
 *
 *  Reference: Nocedal and Wright (2006), Numerical Optimization, 2nd ed., Section 7.2.
 */
#ifndef DATAMUNGE_BAYES_MAP_H
#define DATAMUNGE_BAYES_MAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief L-BFGS controls (the line-search controls keep their L-BFGS defaults). */
typedef struct datamunge_bayes_MAPOptions {
  size_t max_iterations; /**< Maximum L-BFGS iterations (default 500). */
  double tolerance;      /**< Gradient-norm and value-change stop (default 1e-8). */
  size_t history_size;   /**< Stored curvature pairs (default 10). */
} datamunge_bayes_MAPOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_bayes_MAPOptions datamunge_bayes_MAPOptions_default(void);

/** @brief Maximises @p log_posterior from @p coordinates, updating them in place.
 *  @param options Controls (NULL means the defaults).
 *  @param log_posterior Log posterior with its gradient (callbacks receive the L-BFGS points).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the log posterior at the final point (the negated L-BFGS value).
 *  @return DATAMUNGE_OK, a datamunge_optim_LBFGS_optimize() status, a callback's status, or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_map_optimize(const datamunge_bayes_MAPOptions* options,
                                                             const datamunge_optim_DifferentiableFunction* log_posterior,
                                                             double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_MAP_H */
