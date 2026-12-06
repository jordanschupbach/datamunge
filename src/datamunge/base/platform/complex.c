/** @file complex.c
 *  @brief Complex multiplication and division for compilers without a native complex type. */
#include "complex.h"

#if defined(DATAMUNGE_SOFTWARE_COMPLEX) || defined(__STDC_NO_COMPLEX__)
#include <float.h>
#include <stdbool.h>

/** @brief Keep an infinite coordinate's sign and replace other coordinates with signed zero. */
static double unit_or_zero(double x) {
  return copysign(isinf(x) ? 1.0 : 0.0, x);
}

/** @brief Replace NaN with signed zero for recovery of an infinite result. */
static double without_nan(double x) {
  return isnan(x) ? copysign(0.0, x) : x;
}

datamunge_complex datamunge_complex_mul(datamunge_complex a, datamunge_complex b) {
  const double            ac = a.re * b.re, bd = a.im * b.im, ad = a.re * b.im, bc = a.im * b.re;
  const datamunge_complex out = {ac - bd, ad + bc};
  if (!isnan(out.re) || !isnan(out.im))
    return out;

  // Recover an infinite result when an intermediate 0 * infinity or infinity - infinity
  // made both coordinates NaN.
  const bool infinite_a = isinf(a.re) || isinf(a.im);
  const bool infinite_b = isinf(b.re) || isinf(b.im);
  if (infinite_a) {
    a = datamunge_complex_make(unit_or_zero(a.re), unit_or_zero(a.im));
    b = datamunge_complex_make(without_nan(b.re), without_nan(b.im));
  }
  if (infinite_b) {
    b = datamunge_complex_make(unit_or_zero(b.re), unit_or_zero(b.im));
    a = datamunge_complex_make(without_nan(a.re), without_nan(a.im));
  }
  if (!infinite_a && !infinite_b) {
    if (!isinf(ac) && !isinf(bd) && !isinf(ad) && !isinf(bc))
      return out;
    a = datamunge_complex_make(without_nan(a.re), without_nan(a.im));
    b = datamunge_complex_make(without_nan(b.re), without_nan(b.im));
  }
  return datamunge_complex_make(
      INFINITY * (a.re * b.re - a.im * b.im), INFINITY * (a.re * b.im + a.im * b.re));
}

datamunge_complex datamunge_complex_div(datamunge_complex a, datamunge_complex b) {
  const double magnitude        = fmax(fabs(b.re), fabs(b.im));
  const bool   finite_numerator = isfinite(a.re) && isfinite(a.im);
  if (magnitude == 0.0 && b.re == 0.0 && b.im == 0.0) {
    const double infinity = copysign(INFINITY, b.re);
    return datamunge_complex_make(infinity * a.re, infinity * a.im);
  }
  if (isinf(magnitude) && finite_numerator) {
    b = datamunge_complex_make(unit_or_zero(b.re), unit_or_zero(b.im));
    // Scale down before adding, so finite maximum-sized coordinates cannot overflow.
    return datamunge_complex_make(
        0.0 * (a.re * 0.5 * b.re + a.im * 0.5 * b.im),
        0.0 * (a.im * 0.5 * b.re - a.re * 0.5 * b.im));
  }
  if ((isinf(a.re) || isinf(a.im)) && magnitude > 0.0 && isfinite(magnitude)) {
    a                  = datamunge_complex_make(unit_or_zero(a.re), unit_or_zero(a.im));
    const int exponent = ilogb(magnitude);
    b                  = datamunge_complex_make(scalbn(b.re, -exponent), scalbn(b.im, -exponent));
    return datamunge_complex_make(
        INFINITY * (a.re * b.re + a.im * b.im), INFINITY * (a.im * b.re - a.re * b.im));
  }
  if (!finite_numerator || !isfinite(b.re) || !isfinite(b.im) || magnitude == 0.0)
    return datamunge_complex_make(NAN, NAN);

#if LDBL_MAX_EXP >= 2 * DBL_MAX_EXP + 1 && LDBL_MIN_EXP <= 2 * (DBL_MIN_EXP - DBL_MANT_DIG)
  // Widen before multiplying so both the smallest and largest finite doubles can be squared.
  const long double ar = a.re, ai = a.im, br = b.re, bi = b.im;
  const long double denominator = br * br + bi * bi;
  return datamunge_complex_make(
      (double)((ar * br + ai * bi) / denominator), (double)((ai * br - ar * bi) / denominator));
#else
  const int    exponent = ilogb(magnitude);
  const double br = scalbn(b.re, -exponent), bi = scalbn(b.im, -exponent);
  const double denominator = br * br + bi * bi;
  // Normalize the numerator only when its magnitude threatens to overflow the dot products.
  const int    shift = fmax(fabs(a.re), fabs(a.im)) > DBL_MAX / 8.0 ? 3 : 0;
  const double ar = scalbn(a.re, -shift), ai = scalbn(a.im, -shift);
  return datamunge_complex_make(
      scalbn((ar * br + ai * bi) / denominator, shift - exponent),
      scalbn((ai * br - ar * bi) / denominator, shift - exponent));
#endif
}
#endif
