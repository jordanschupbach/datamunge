/** @file vector_function.h
 *  @brief C callback for a vector-valued function R^n -> R^m: the state-transition or
 *         observation model of the nonlinear filters (extended, unscented and ensemble Kalman
 *         filters, particle filter).
 *
 *  C++: datamunge/filter/vector_function.hpp (the director interface VectorFunction) is adapted
 *  to this vtable by the filter wrappers.
 */
#ifndef DATAMUNGE_FILTER_VECTOR_FUNCTION_H
#define DATAMUNGE_FILTER_VECTOR_FUNCTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluates the function at @p x (@p n values).
 *  @param self The function's state.
 *  @param x The argument.
 *  @param n Its length.
 *  @param out Receives the value, allocated with datamunge_alloc() and released by the caller
 *         (NULL is allowed when @p out_size is 0).
 *  @param out_size Receives its length.
 *  @return DATAMUNGE_OK or an error status (the filter stops and returns it). */
typedef datamunge_status (*datamunge_filter_VectorFunction_evaluate_fn)(void* self, const double* x, size_t n,
                                                                         double** out, size_t* out_size);

/** @brief A borrowed vector function: callback plus its state. */
typedef struct datamunge_filter_VectorFunction {
  datamunge_filter_VectorFunction_evaluate_fn evaluate; /**< The callback. */
  void* self;                                           /**< Passed to evaluate. */
} datamunge_filter_VectorFunction;

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_VECTOR_FUNCTION_H */
