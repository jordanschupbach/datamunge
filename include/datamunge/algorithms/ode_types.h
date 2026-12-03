/** @file ode_types.h
 *  @brief Shared ordinary-differential-equation callback and solution types for the C solvers.
 *
 *  C++: datamunge/algorithms/ode_types.hpp (OdeSystem std::function alias, OdeSolution) holds
 *  the same concepts; C solvers take this callback and fill this struct, and the C++ wrappers
 *  adapt std::function through a trampoline.
 */
#ifndef DATAMUNGE_ALGORITHMS_ODE_TYPES_H
#define DATAMUNGE_ALGORITHMS_ODE_TYPES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Right-hand side dy/dt = f(t, y): writes @p dim derivatives to @p dydt.
 *  A non-OK status aborts the solver and is returned to its caller. */
typedef datamunge_status (*datamunge_algorithms_OdeSystem)(double t, const double* y, size_t dim, double* dydt,
                                                            void* user);

/** @brief Sampled solution: @c count times and @c count rows of @c dim states (row-major).
 *  A library-produced solution owns @c t and @c y; release both with datamunge_free(). */
typedef struct datamunge_algorithms_OdeSolution {
  size_t count; /**< Number of samples. */
  size_t dim;   /**< State dimension. */
  double* t;    /**< Sample times. */
  double* y;    /**< States, row i at y[i * dim]. */
} datamunge_algorithms_OdeSolution;

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ODE_TYPES_H */
