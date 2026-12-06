/** @file dual.h
 *  @brief Inlined Dual arithmetic for forward-mode automatic differentiation (C++: dual.hpp). */
#ifndef DATAMUNGE_AUTODIFF_DUAL_H
#define DATAMUNGE_AUTODIFF_DUAL_H

#include <datamunge/base/export.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief A first-order dual number. */
typedef struct {
  double value;      /**< Primal value. */
  double derivative; /**< Derivative along the seed direction. */
} datamunge_autodiff_Dual;

/** @brief Add the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_add(datamunge_autodiff_Dual a, datamunge_autodiff_Dual b) {
  const datamunge_autodiff_Dual result = {a.value + b.value, a.derivative + b.derivative};
  return result;
}

/** @brief Subtract the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_sub(datamunge_autodiff_Dual a, datamunge_autodiff_Dual b) {
  const datamunge_autodiff_Dual result = {a.value - b.value, a.derivative - b.derivative};
  return result;
}

/** @brief Negate the operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_neg(datamunge_autodiff_Dual a) {
  const datamunge_autodiff_Dual result = {-a.value, -a.derivative};
  return result;
}

/** @brief Multiply the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_mul(datamunge_autodiff_Dual a, datamunge_autodiff_Dual b) {
  const datamunge_autodiff_Dual result = {
      a.value * b.value, a.derivative * b.value + a.value * b.derivative};
  return result;
}

/** @brief Divide by the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_div(datamunge_autodiff_Dual a, datamunge_autodiff_Dual b) {
  const datamunge_autodiff_Dual result = {
      a.value / b.value, (a.derivative * b.value - a.value * b.derivative) / (b.value * b.value)};
  return result;
}

/** @brief Add the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_add_scalar(datamunge_autodiff_Dual a, double s) {
  const datamunge_autodiff_Dual result = {a.value + s, a.derivative};
  return result;
}

/** @brief Subtract the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_sub_scalar(datamunge_autodiff_Dual a, double s) {
  const datamunge_autodiff_Dual result = {a.value - s, a.derivative};
  return result;
}

/** @brief Multiply the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_mul_scalar(datamunge_autodiff_Dual a, double s) {
  const datamunge_autodiff_Dual result = {a.value * s, a.derivative * s};
  return result;
}

/** @brief Divide by the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_div_scalar(datamunge_autodiff_Dual a, double s) {
  const datamunge_autodiff_Dual result = {a.value / s, a.derivative / s};
  return result;
}

/** @brief Subtract the number from a scalar.
 *  @param s Ordinary scalar operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_scalar_sub(double s, datamunge_autodiff_Dual a) {
  const datamunge_autodiff_Dual result = {s - a.value, -a.derivative};
  return result;
}

/** @brief Raise to an ordinary scalar exponent.
 *  @param x Value and seed derivatives to transform.
 *  @param p Ordinary scalar exponent.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual
datamunge_autodiff_Dual_pow(datamunge_autodiff_Dual x, double p) {
  const double                  v      = pow(x.value, p);
  const double                  local  = p * pow(x.value, p - 1.0);
  const datamunge_autodiff_Dual result = {v, local * x.derivative};
  return result;
}

/** @brief Evaluate the exponential.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_exp(datamunge_autodiff_Dual x) {
  const double                  v      = exp(x.value);
  const datamunge_autodiff_Dual result = {v, v * x.derivative};
  return result;
}

/** @brief Evaluate the natural logarithm.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_log(datamunge_autodiff_Dual x) {
  const datamunge_autodiff_Dual result = {log(x.value), x.derivative / x.value};
  return result;
}

/** @brief Evaluate the square root.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_sqrt(datamunge_autodiff_Dual x) {
  const double                  v      = sqrt(x.value);
  const datamunge_autodiff_Dual result = {v, x.derivative / (2.0 * v)};
  return result;
}

/** @brief Evaluate the sine.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_sin(datamunge_autodiff_Dual x) {
  const datamunge_autodiff_Dual result = {sin(x.value), cos(x.value) * x.derivative};
  return result;
}

/** @brief Evaluate the cosine.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_cos(datamunge_autodiff_Dual x) {
  const datamunge_autodiff_Dual result = {cos(x.value), -sin(x.value) * x.derivative};
  return result;
}

/** @brief Evaluate the tangent.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_tan(datamunge_autodiff_Dual x) {
  const double                  c      = cos(x.value);
  const datamunge_autodiff_Dual result = {tan(x.value), x.derivative / (c * c)};
  return result;
}

/** @brief Evaluate the hyperbolic tangent.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_tanh(datamunge_autodiff_Dual x) {
  const double                  v      = tanh(x.value);
  const datamunge_autodiff_Dual result = {v, (1.0 - v * v) * x.derivative};
  return result;
}

/** @brief Evaluate the absolute value.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_Dual datamunge_autodiff_Dual_abs(datamunge_autodiff_Dual x) {
  const datamunge_autodiff_Dual result = {
      fabs(x.value), x.value >= 0.0 ? x.derivative : -x.derivative};
  return result;
}

DATAMUNGE_C_END
#endif
