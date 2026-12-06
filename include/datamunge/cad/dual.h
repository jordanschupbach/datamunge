// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file dual.h
 *  @brief Fixed-size forward-mode dual numbers and Jacobian column bookkeeping.
 */
#ifndef DATAMUNGE_CAD_C_DUAL_H
#define DATAMUNGE_CAD_C_DUAL_H

#include <datamunge/base/export.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief Maximum number of locally differentiated solver parameters. */
#define DATAMUNGE_CAD_DUAL_SLOTS 16

/** @brief Default squared length added to soften singular residual derivatives. */
#define DATAMUNGE_CAD_DUAL_SOFTENING 1e-24

/** @brief One residual value and its local partial derivatives. */
typedef struct datamunge_cad_Dual {
  double v;                           /**< Residual value. */
  double d[DATAMUNGE_CAD_DUAL_SLOTS]; /**< Derivatives in local parameter order. */
} datamunge_cad_Dual;

/** @brief Tracks which local derivatives contribute to which global Jacobian columns. */
typedef struct datamunge_cad_LocalVars {
  int column[DATAMUNGE_CAD_DUAL_SLOTS]; /**< Global Jacobian column for each occupied slot. */
  int count;                            /**< Number of assigned slots. Initialize to zero. */
} datamunge_cad_LocalVars;

/** @brief Creates a constant with zero derivatives. */
DATAMUNGE_C_INLINE datamunge_cad_Dual datamunge_cad_dual_constant(double value) {
  datamunge_cad_Dual result = {value, {0}};
  return result;
}

/** @brief Adds the values and corresponding derivatives of two dual numbers.
 *
 *  Each derivative pointer has DATAMUNGE_CAD_DUAL_SLOTS entries. The output may
 *  be exactly the same array as either input.
 *  @param a Left value.
 *  @param ad Left derivative array.
 *  @param b Right value.
 *  @param bd Right derivative array.
 *  @param rd Receives the derivatives.
 *  @return Sum of the values.
 */
DATAMUNGE_C_INLINE double
datamunge_cad_dual_add_into(double a, const double* ad, double b, const double* bd, double* rd) {
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = ad[i] + bd[i];
  return a + b;
}

/** @brief Subtracts two duals. The derivative arrays follow datamunge_cad_dual_add_into(). */
DATAMUNGE_C_INLINE double datamunge_cad_dual_subtract_into(
    double        a,
    const double* ad,
    double        b,
    const double* bd,
    double*       rd) {
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = ad[i] - bd[i];
  return a - b;
}

/** @brief Multiplies two duals using the product rule. */
DATAMUNGE_C_INLINE double datamunge_cad_dual_multiply_into(
    double        a,
    const double* ad,
    double        b,
    const double* bd,
    double*       rd) {
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = ad[i] * b + a * bd[i];
  return a * b;
}

/** @brief Divides two duals using the quotient rule and ordinary floating-point division. */
DATAMUNGE_C_INLINE double
datamunge_cad_dual_divide_into(double a, const double* ad, double b, const double* bd, double* rd) {
  const double value   = a / b;
  const double inverse = 1.0 / (b * b);
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = (ad[i] * b - a * bd[i]) * inverse;
  return value;
}

/** @brief Takes a square root and applies zero derivative scale at zero or for an undefined root.
 */
DATAMUNGE_C_INLINE double datamunge_cad_dual_sqrt_into(double a, const double* ad, double* rd) {
  const double value = sqrt(a);
  const double scale = value > 0.0 ? 0.5 / value : 0.0;
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = ad[i] * scale;
  return value;
}

/** @brief Computes atan2(y,x) and its derivatives, with zero derivative scale at the origin. */
DATAMUNGE_C_INLINE double
datamunge_cad_dual_atan2_into(double y, const double* yd, double x, const double* xd, double* rd) {
  const double value       = atan2(y, x);
  const double denominator = x * x + y * y;
  const double scale       = denominator > 0.0 ? 1.0 / denominator : 0.0;
  for (int i = 0; i < DATAMUNGE_CAD_DUAL_SLOTS; ++i)
    rd[i] = (x * yd[i] - y * xd[i]) * scale;
  return value;
}

/** @brief Computes a softened absolute value and its derivatives as sqrt(a*a + squared). */
DATAMUNGE_C_INLINE double
datamunge_cad_dual_smooth_abs_into(double a, const double* ad, double squared, double* rd) {
  const double zero[DATAMUNGE_CAD_DUAL_SLOTS] = {0};
  const double product                        = datamunge_cad_dual_multiply_into(a, ad, a, ad, rd);
  const double softened = datamunge_cad_dual_add_into(product, rd, squared, zero, rd);
  return datamunge_cad_dual_sqrt_into(softened, rd, rd);
}

/** @brief Seeds one derivative for a new Jacobian column.
 *
 *  A negative column or full slot map leaves the map and the zero gradient alone.
 *  @param column Map with DATAMUNGE_CAD_DUAL_SLOTS entries.
 *  @param count Current number of local slots, incremented if a slot is assigned.
 *  @param global_column Column number or negative for a constant.
 *  @param derivative Fresh zero derivative array.
 */
DATAMUNGE_C_INLINE void
datamunge_cad_dual_seed(int* column, int* count, int global_column, double* derivative) {
  if (global_column < 0 || *count < 0 || *count >= DATAMUNGE_CAD_DUAL_SLOTS)
    return;
  derivative[*count] = 1.0;
  column[*count]     = global_column;
  ++*count;
}

/** @brief Returns the sum of two dual numbers. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_add(datamunge_cad_Dual a, datamunge_cad_Dual b) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_add_into(a.v, a.d, b.v, b.d, result.d);
  return result;
}

/** @brief Returns the difference of two dual numbers. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_subtract(datamunge_cad_Dual a, datamunge_cad_Dual b) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_subtract_into(a.v, a.d, b.v, b.d, result.d);
  return result;
}

/** @brief Returns the product of two dual numbers. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_multiply(datamunge_cad_Dual a, datamunge_cad_Dual b) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_multiply_into(a.v, a.d, b.v, b.d, result.d);
  return result;
}

/** @brief Returns the quotient of two dual numbers. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_divide(datamunge_cad_Dual a, datamunge_cad_Dual b) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_divide_into(a.v, a.d, b.v, b.d, result.d);
  return result;
}

/** @brief Returns the square root and derivatives of a dual number. */
DATAMUNGE_C_INLINE datamunge_cad_Dual datamunge_cad_dual_sqrt(datamunge_cad_Dual a) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_sqrt_into(a.v, a.d, result.d);
  return result;
}

/** @brief Returns the angle atan2(y,x) and derivatives. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_atan2(datamunge_cad_Dual y, datamunge_cad_Dual x) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_atan2_into(y.v, y.d, x.v, x.d, result.d);
  return result;
}

/** @brief Returns the softened absolute value and derivatives. */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_smooth_abs(datamunge_cad_Dual a, double squared) {
  datamunge_cad_Dual result;
  result.v = datamunge_cad_dual_smooth_abs_into(a.v, a.d, squared, result.d);
  return result;
}

/** @brief Creates a variable for a Jacobian column, or a constant when no slot is assigned.
 *  @param vars Local column bookkeeping.
 *  @param value Parameter value.
 *  @param global_column Its global Jacobian column or negative for a constant.
 *  @return A dual with one derivative equal to one for a new variable, or zero derivatives.
 *  @par Example
 *  @code
 *  datamunge_cad_LocalVars vars = {0};
 *  datamunge_cad_Dual x = datamunge_cad_dual_variable(&vars, 3.0, 5);
 *  datamunge_cad_Dual square = datamunge_cad_dual_multiply(x, x);
 *  // square.v is 9, square.d[0] is 6, and vars.column[0] is 5.
 *  @endcode
 */
DATAMUNGE_C_INLINE datamunge_cad_Dual
datamunge_cad_dual_variable(datamunge_cad_LocalVars* vars, double value, int global_column) {
  datamunge_cad_Dual result = datamunge_cad_dual_constant(value);
  datamunge_cad_dual_seed(vars->column, &vars->count, global_column, result.d);
  return result;
}

DATAMUNGE_C_END
#endif
