/** @file source_function.h
 *  @brief Callback contracts for finite-element source terms.
 *  C++: datamunge/fem/source_function.hpp. */
#ifndef DATAMUNGE_FEM_SOURCE_FUNCTION_H
#define DATAMUNGE_FEM_SOURCE_FUNCTION_H

#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluate a scalar source f(x) for the one-dimensional solver.
 *  @param self Borrowed user state supplied to the solver.
 *  @param x Quadrature coordinate.
 *  @param out Receives the scalar source value on success.
 *  @return DATAMUNGE_OK, or a failure that stops the solve. */
typedef datamunge_status (*datamunge_fem_ScalarField1DFn)(void* self, double x, double* out);

/** @brief Evaluate a scalar source f(x, y) for the two-dimensional solver.
 *  @param self Borrowed user state supplied to the solver.
 *  @param x Horizontal quadrature coordinate.
 *  @param y Vertical quadrature coordinate.
 *  @param out Receives the scalar source value on success.
 *  @return DATAMUNGE_OK, or a failure that stops the solve. */
typedef datamunge_status (*datamunge_fem_ScalarField2DFn)(void* self, double x, double y, double* out);

DATAMUNGE_C_END
#endif
