/** @file hyperdual.h
 *  @brief Inlined HyperDual arithmetic for forward-mode automatic differentiation (C++:
 * hyperdual.hpp). */
#ifndef DATAMUNGE_AUTODIFF_HYPERDUAL_H
#define DATAMUNGE_AUTODIFF_HYPERDUAL_H

#include <datamunge/base/export.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief A second-order hyperdual number. */
typedef struct {
  double value;    /**< Primal value. */
  double eps1;     /**< Derivative along the first seed direction. */
  double eps2;     /**< Derivative along the second seed direction. */
  double eps1eps2; /**< Mixed directional derivative. */
} datamunge_autodiff_HyperDual;

/** @brief Add the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_add(datamunge_autodiff_HyperDual a, datamunge_autodiff_HyperDual b) {
  const datamunge_autodiff_HyperDual result = {
      a.value + b.value, a.eps1 + b.eps1, a.eps2 + b.eps2, a.eps1eps2 + b.eps1eps2};
  return result;
}

/** @brief Subtract the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_sub(datamunge_autodiff_HyperDual a, datamunge_autodiff_HyperDual b) {
  const datamunge_autodiff_HyperDual result = {
      a.value - b.value, a.eps1 - b.eps1, a.eps2 - b.eps2, a.eps1eps2 - b.eps1eps2};
  return result;
}

/** @brief Negate the operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_neg(datamunge_autodiff_HyperDual a) {
  const datamunge_autodiff_HyperDual result = {-a.value, -a.eps1, -a.eps2, -a.eps1eps2};
  return result;
}

/** @brief Multiply the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param b Right operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_mul(datamunge_autodiff_HyperDual a, datamunge_autodiff_HyperDual b) {
  const datamunge_autodiff_HyperDual result = {
      a.value * b.value,
      a.value * b.eps1 + a.eps1 * b.value,
      a.value * b.eps2 + a.eps2 * b.value,
      a.value * b.eps1eps2 + a.eps1 * b.eps2 + a.eps2 * b.eps1 + a.eps1eps2 * b.value};
  return result;
}

/** @brief Add the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_add_scalar(datamunge_autodiff_HyperDual a, double s) {
  const datamunge_autodiff_HyperDual result = {a.value + s, a.eps1, a.eps2, a.eps1eps2};
  return result;
}

/** @brief Subtract the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_sub_scalar(datamunge_autodiff_HyperDual a, double s) {
  const datamunge_autodiff_HyperDual result = {a.value - s, a.eps1, a.eps2, a.eps1eps2};
  return result;
}

/** @brief Multiply the operands.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_mul_scalar(datamunge_autodiff_HyperDual a, double s) {
  const datamunge_autodiff_HyperDual result = {a.value * s, a.eps1 * s, a.eps2 * s, a.eps1eps2 * s};
  return result;
}

/** @brief Divide by the right operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @param s Ordinary scalar operand.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_div_scalar(datamunge_autodiff_HyperDual a, double s) {
  const datamunge_autodiff_HyperDual result = {a.value / s, a.eps1 / s, a.eps2 / s, a.eps1eps2 / s};
  return result;
}

/** @brief Subtract the number from a scalar.
 *  @param s Ordinary scalar operand.
 *  @param a Left operand, or the sole operand for negation.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_scalar_sub(double s, datamunge_autodiff_HyperDual a) {
  const datamunge_autodiff_HyperDual result = {s - a.value, -a.eps1, -a.eps2, -a.eps1eps2};
  return result;
}

/** @brief Compose the scalar function using its first two derivatives.
 *  @param f0 Function value at the primal input.
 *  @param f1 First derivative at the primal input.
 *  @param f2 Second derivative at the primal input.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual datamunge_autodiff_HyperDual_hyperdual_chain(
    double                       f0,
    double                       f1,
    double                       f2,
    datamunge_autodiff_HyperDual x) {
  const datamunge_autodiff_HyperDual result = {
      f0, f1 * x.eps1, f1 * x.eps2, f2 * x.eps1 * x.eps2 + f1 * x.eps1eps2};
  return result;
}

/** @brief Evaluate the reciprocal.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_reciprocal(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  return datamunge_autodiff_HyperDual_hyperdual_chain(
      1.0 / v, -1.0 / (v * v), 2.0 / (v * v * v), x);
}

/** @brief Raise to an ordinary scalar exponent.
 *  @param x Value and seed derivatives to transform.
 *  @param p Ordinary scalar exponent.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_pow(datamunge_autodiff_HyperDual x, double p) {
  const double v = x.value;
  return datamunge_autodiff_HyperDual_hyperdual_chain(
      pow(v, p), p * pow(v, p - 1.0), p * (p - 1.0) * pow(v, p - 2.0), x);
}

/** @brief Evaluate the exponential.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_exp(datamunge_autodiff_HyperDual x) {
  const double v = exp(x.value);
  return datamunge_autodiff_HyperDual_hyperdual_chain(v, v, v, x);
}

/** @brief Evaluate the natural logarithm.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_log(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  return datamunge_autodiff_HyperDual_hyperdual_chain(log(v), 1.0 / v, -1.0 / (v * v), x);
}

/** @brief Evaluate the square root.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_sqrt(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  const double s = sqrt(v);
  return datamunge_autodiff_HyperDual_hyperdual_chain(s, 0.5 / s, -0.25 / (v * s), x);
}

/** @brief Evaluate the sine.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_sin(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  return datamunge_autodiff_HyperDual_hyperdual_chain(sin(v), cos(v), -sin(v), x);
}

/** @brief Evaluate the cosine.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_cos(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  return datamunge_autodiff_HyperDual_hyperdual_chain(cos(v), -sin(v), -cos(v), x);
}

/** @brief Evaluate the tangent.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_tan(datamunge_autodiff_HyperDual x) {
  const double v    = x.value;
  const double t    = tan(v);
  const double sec2 = 1.0 + t * t;
  return datamunge_autodiff_HyperDual_hyperdual_chain(t, sec2, 2.0 * t * sec2, x);
}

/** @brief Evaluate the hyperbolic tangent.
 *  @param x Value and seed derivatives to transform.
 *  @return The primal result and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_tanh(datamunge_autodiff_HyperDual x) {
  const double v = x.value;
  const double t = tanh(v);
  return datamunge_autodiff_HyperDual_hyperdual_chain(t, 1.0 - t * t, -2.0 * t * (1.0 - t * t), x);
}

/** @brief Divide by a hyperdual using the product with its reciprocal.
 *  @param a Numerator.
 *  @param b Denominator.
 *  @return The primal quotient and propagated derivatives. */
DATAMUNGE_C_INLINE datamunge_autodiff_HyperDual
datamunge_autodiff_HyperDual_div(datamunge_autodiff_HyperDual a, datamunge_autodiff_HyperDual b) {
  return datamunge_autodiff_HyperDual_mul(a, datamunge_autodiff_HyperDual_reciprocal(b));
}

DATAMUNGE_C_END
#endif
