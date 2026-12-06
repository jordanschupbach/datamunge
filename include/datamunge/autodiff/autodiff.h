/** @file autodiff.h
 *  @brief Callback-based automatic differentiation drivers (C++: autodiff.hpp). */
#ifndef DATAMUNGE_AUTODIFF_AUTODIFF_H
#define DATAMUNGE_AUTODIFF_AUTODIFF_H

#include <datamunge/autodiff/dual.h>
#include <datamunge/autodiff/hyperdual.h>
#include <datamunge/autodiff/tape.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluate one C-selected coordinate or pair of seed directions.
 *  @param userdata Caller context.
 *  @param first First seed index.
 *  @param second Second seed index, equal to first for a first-order evaluation.
 *  @return DATAMUNGE_OK or an error to stop the schedule. */
typedef datamunge_status (
    *datamunge_autodiff_SeedVisitor)(void* userdata, size_t first, size_t second);

/** @brief Advance a first-order seed cursor.
 *  @param count Number of input coordinates.
 *  @param cursor Next coordinate to visit, initialized to zero.
 *  @param seed Receives the selected coordinate when one remains.
 *  @return Nonzero when a seed was selected, zero when all seeds have been visited. */
DATAMUNGE_C_INLINE int datamunge_autodiff_next_forward(size_t count, size_t* cursor, size_t* seed) {
  if (*cursor >= count)
    return 0;
  *seed = (*cursor)++;
  return 1;
}

/** @brief Visit each first-order seed in coordinate order.
 *  @param count Number of input coordinates.
 *  @param visit Evaluation callback.
 *  @param userdata Callback context.
 *  @return DATAMUNGE_OK or the first callback error. */
DATAMUNGE_C_INLINE datamunge_status datamunge_autodiff_visit_forward(
    size_t                         count,
    datamunge_autodiff_SeedVisitor visit,
    void*                          userdata) {
  size_t cursor = 0, i = 0;
  while (datamunge_autodiff_next_forward(count, &cursor, &i))
    DATAMUNGE_TRY(visit(userdata, i, i));
  return DATAMUNGE_OK;
}

/** @brief Visit each upper-triangle Hessian pair in row order.
 *  @param count Number of input coordinates.
 *  @param visit Evaluation callback.
 *  @param userdata Callback context.
 *  @return DATAMUNGE_OK or the first callback error. */
DATAMUNGE_C_INLINE datamunge_status datamunge_autodiff_visit_hessian(
    size_t                         count,
    datamunge_autodiff_SeedVisitor visit,
    void*                          userdata) {
  for (size_t i = 0; i < count; ++i)
    for (size_t j = i; j < count; ++j)
      DATAMUNGE_TRY(visit(userdata, i, j));
  return DATAMUNGE_OK;
}

/** @brief Initialize one dual coordinate for a first-order evaluation.
 *  @param value Primal coordinate value.
 *  @param index Coordinate being initialized.
 *  @param seed Coordinate seeded with one.
 *  @return A dual input for the evaluation. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_seed_dual(double value, size_t index, size_t seed) {
  const datamunge_autodiff_Dual input = {value, index == seed ? 1.0 : 0.0};
  return input;
}

/** @brief Initialize one hyperdual coordinate for a mixed-partial evaluation.
 *  @param value Primal coordinate value.
 *  @param index Coordinate being initialized.
 *  @param first Coordinate seeded in the first direction.
 *  @param second Coordinate seeded in the second direction.
 *  @return A hyperdual input with no initial mixed derivative. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_seed_hyperdual(double value, size_t index, size_t first, size_t second) {
  const datamunge_autodiff_HyperDual input = {
      value, index == first ? 1.0 : 0.0, index == second ? 1.0 : 0.0, 0.0};
  return input;
}

/** @brief Evaluate one scalar function on a seeded dual input.
 *  @param userdata Caller context.
 *  @param input Seeded number.
 *  @param out Receives the output number.
 *  @return DATAMUNGE_OK or the evaluation error. */
typedef datamunge_status (*datamunge_autodiff_DualScalarFn)(
    void*                    userdata,
    datamunge_autodiff_Dual  input,
    datamunge_autodiff_Dual* out);

/** @brief Evaluate a scalar function on an array of seeded dual inputs.
 *  @param userdata Caller context.
 *  @param input Borrowed array of @p count dual numbers.
 *  @param count Number of inputs.
 *  @param out Receives the output number.
 *  @return DATAMUNGE_OK or the evaluation error. */
typedef datamunge_status (*datamunge_autodiff_DualGradientFn)(
    void*                          userdata,
    const datamunge_autodiff_Dual* input,
    size_t                         count,
    datamunge_autodiff_Dual*       out);

/** @brief Evaluate the output derivatives for one seeded Jacobian column.
 *  @param userdata Caller context.
 *  @param input Borrowed array of @p count dual inputs.
 *  @param count Number of inputs.
 *  @param derivatives Receives the borrowed array of output derivatives, valid until the next
 * evaluation or driver return.
 *  @param rows Receives the length of the derivative array.
 *  @return DATAMUNGE_OK or the evaluation error. */
typedef datamunge_status (*datamunge_autodiff_JacobianFn)(
    void*                          userdata,
    const datamunge_autodiff_Dual* input,
    size_t                         count,
    const double**                 derivatives,
    size_t*                        rows);

/** @brief Evaluate a scalar function on an array of hyperdual inputs.
 *  @param userdata Caller context.
 *  @param input Borrowed array of @p count seeded numbers.
 *  @param count Number of inputs.
 *  @param out Receives the output number.
 *  @return DATAMUNGE_OK or the evaluation error. */
typedef datamunge_status (*datamunge_autodiff_HessianFn)(
    void*                               userdata,
    const datamunge_autodiff_HyperDual* input,
    size_t                              count,
    datamunge_autodiff_HyperDual*       out);

/** @brief Evaluate a scalar function while recording its reverse-mode graph.
 *  @param userdata Caller context.
 *  @param tape Tape receiving any new nodes.
 *  @param input Borrowed array of @p count leaves on that tape.
 *  @param count Number of inputs.
 *  @param out Receives the output variable.
 *  @return DATAMUNGE_OK or the evaluation error. */
typedef datamunge_status (*datamunge_autodiff_ReverseFn)(
    void*                         userdata,
    datamunge_autodiff_Tape*      tape,
    const datamunge_autodiff_Var* input,
    size_t                        count,
    datamunge_autodiff_Var*       out);

/** @brief Evaluate one first derivative with a unit seed.
 *  @param fn Function to evaluate.
 *  @param userdata Context passed to fn.
 *  @param x Primal input.
 *  @param out Receives the derivative on success.
 *  @return DATAMUNGE_OK or the callback's error. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_derivative(
    datamunge_autodiff_DualScalarFn fn,
    void*                           userdata,
    double                          x,
    double*                         out);

/** @brief Compute one scalar gradient using a forward evaluation per input.
 *  @param fn Function to evaluate.
 *  @param userdata Context passed to fn.
 *  @param x Primal input array.
 *  @param count Number of inputs.
 *  @param out Caller buffer of @p count derivatives. An error may leave earlier entries written.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_gradient_forward(
    datamunge_autodiff_DualGradientFn fn,
    void*                             userdata,
    const double*                     x,
    size_t                            count,
    double*                           out);

/** @brief Compute a row-major Jacobian with one forward evaluation per input.
 *  @param fn Function to evaluate.
 *  @param userdata Context passed to fn.
 *  @param x Primal input array.
 *  @param count Number of inputs and Jacobian columns. With zero inputs the result is empty.
 *  @param out Receives the flattened Jacobian on success. Release with datamunge_free().
 *  @param rows Receives the first evaluation's output count. Subsequent shorter columns are
 * zero-padded.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_LENGTH_ERROR for too many outputs or
 * insufficient representable storage, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_jacobian_forward(
    datamunge_autodiff_JacobianFn fn,
    void*                         userdata,
    const double*                 x,
    size_t                        count,
    double**                      out,
    size_t*                       rows);

/** @brief Compute the symmetric Hessian with one evaluation per upper-triangle entry.
 *  @param fn Function to evaluate.
 *  @param userdata Context passed to fn.
 *  @param x Primal input array.
 *  @param count Number of inputs.
 *  @param out Caller buffer of count squared entries in row-major order. An error may leave partial
 * results.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_hessian(
    datamunge_autodiff_HessianFn fn,
    void*                        userdata,
    const double*                x,
    size_t                       count,
    double*                      out);

/** @brief Append input leaves for a reverse-mode function.
 *  @param tape Tape receiving the leaves.
 *  @param x Primal input array.
 *  @param count Number of inputs.
 *  @param inputs Caller buffer of @p count variables. An error may leave leaves already appended.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or
 * DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_reverse_seed(
    datamunge_autodiff_Tape* tape,
    const double*            x,
    size_t                   count,
    datamunge_autodiff_Var*  inputs);

/** @brief Gather the input adjoints from one backward sweep.
 *  @param tape Recorded computation.
 *  @param output Index of the output node.
 *  @param inputs Input variables whose indices select the required adjoints.
 *  @param count Number of input variables.
 *  @param out Caller buffer of @p count derivatives.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for an invalid index, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_reverse_adjoint(
    const datamunge_autodiff_Tape* tape,
    size_t                         output,
    const datamunge_autodiff_Var*  inputs,
    size_t                         count,
    double*                        out);

/** @brief Record a scalar function once and compute its value and gradient.
 *  @param fn Function to evaluate. It must keep the supplied tape live throughout the call.
 *  @param userdata Context passed to fn.
 *  @param x Primal input array.
 *  @param count Number of inputs.
 *  @param value Receives the output value on success.
 *  @param out Caller buffer of @p count derivatives.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT
 * for an output from a different tape, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_autodiff_gradient_reverse(
    datamunge_autodiff_ReverseFn fn,
    void*                        userdata,
    const double*                x,
    size_t                       count,
    double*                      value,
    double*                      out);

DATAMUNGE_C_END
#endif
