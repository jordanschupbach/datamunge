/** @file sqp.h
 *  @brief Equality-constrained gradient/projection steps (the library's SQP) over C callbacks.
 *
 *  C++: datamunge/optim/sqp.hpp (class SQP) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SQP_H
#define DATAMUNGE_OPTIM_SQP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief SQP controls (the C++ SQPOptions, same defaults). */
typedef struct datamunge_optim_SQPOptions {
  double step_size;      /**< Gradient step (C++ default 1.0). */
  double regularization; /**< Offset of each constraint row's squared norm (default 1e-6). */
  size_t max_iterations; /**< Maximum iterations (default 200). */
  double tolerance;      /**< Constraint-norm and step-size stop (default 1e-8). */
} datamunge_optim_SQPOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_SQPOptions datamunge_optim_SQPOptions_default(void);

/** @brief Alternates a gradient step with per-row constraint projections, in place.
 *
 *  Each iteration sets x -= step_size * g, then for every constraint row k
 *  x -= J_k c_k / (|J_k|^2 + regularization); stops when |c| and |step_size| are both at most
 *  the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_SQP_optimize(const datamunge_optim_SQPOptions* options,
                                                              const datamunge_optim_EqualityConstrainedFunction* function,
                                                              double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SQP_H */
