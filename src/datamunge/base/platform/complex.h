/** @file complex.h
 *  @brief Native and portable complex arithmetic for the C numerical kernels. */
#ifndef DATAMUNGE_BASE_PLATFORM_COMPLEX_H
#define DATAMUNGE_BASE_PLATFORM_COMPLEX_H

#if !defined(DATAMUNGE_SOFTWARE_COMPLEX) && !defined(__STDC_NO_COMPLEX__)
#include <complex.h>

/** @brief Native double-precision complex value. */
typedef double _Complex datamunge_complex;
/** @brief Native extended-precision complex value. */
typedef long double _Complex datamunge_complex_long;

/** @brief Construct a complex value without multiplying the imaginary part. */
static inline datamunge_complex datamunge_complex_make(double re, double im) {
  return CMPLX(re, im);
}
/** @brief Return the real coordinate. */
static inline double datamunge_complex_re(datamunge_complex value) {
  return creal(value);
}
/** @brief Return the imaginary coordinate. */
static inline double datamunge_complex_im(datamunge_complex value) {
  return cimag(value);
}
/** @brief Add two complex values. */
static inline datamunge_complex datamunge_complex_add(datamunge_complex a, datamunge_complex b) {
  return a + b;
}
/** @brief Multiply two complex values. */
static inline datamunge_complex datamunge_complex_mul(datamunge_complex a, datamunge_complex b) {
  return a * b;
}
/** @brief Divide two complex values. */
static inline datamunge_complex datamunge_complex_div(datamunge_complex a, datamunge_complex b) {
  return a / b;
}

/** @brief Construct an extended-precision complex value. */
static inline datamunge_complex_long datamunge_complex_long_make(long double re, long double im) {
  return CMPLXL(re, im);
}
/** @brief Return the extended-precision real coordinate. */
static inline long double datamunge_complex_long_re(datamunge_complex_long z) {
  return creall(z);
}
/** @brief Return the extended-precision imaginary coordinate. */
static inline long double datamunge_complex_long_im(datamunge_complex_long z) {
  return cimagl(z);
}
/** @brief Add two extended-precision complex values. */
static inline datamunge_complex_long datamunge_complex_long_add(
    datamunge_complex_long a,
    datamunge_complex_long b) {
  return a + b;
}
/** @brief Multiply two extended-precision complex values. */
static inline datamunge_complex_long datamunge_complex_long_mul(
    datamunge_complex_long a,
    datamunge_complex_long b) {
  return a * b;
}
#else
#include <math.h>

/** @brief Software double-precision complex value. */
typedef struct datamunge_complex {
  double re; /**< Real coordinate. */
  double im; /**< Imaginary coordinate. */
} datamunge_complex;
/** @brief Software extended-precision complex value. */
typedef struct datamunge_complex_long {
  long double re; /**< Real coordinate. */
  long double im; /**< Imaginary coordinate. */
} datamunge_complex_long;

/** @brief Construct a complex value without multiplying the imaginary part. */
static inline datamunge_complex datamunge_complex_make(double re, double im) {
  return (datamunge_complex){re, im};
}
/** @brief Return the real coordinate. */
static inline double datamunge_complex_re(datamunge_complex value) {
  return value.re;
}
/** @brief Return the imaginary coordinate. */
static inline double datamunge_complex_im(datamunge_complex value) {
  return value.im;
}
/** @brief Add two complex values. */
static inline datamunge_complex datamunge_complex_add(datamunge_complex a, datamunge_complex b) {
  return datamunge_complex_make(a.re + b.re, a.im + b.im);
}
/** @brief Multiply two complex values, preserving infinite products when possible. */
datamunge_complex datamunge_complex_mul(datamunge_complex a, datamunge_complex b);
/** @brief Divide two complex values, using widened arithmetic or scaled components. */
datamunge_complex datamunge_complex_div(datamunge_complex a, datamunge_complex b);

/** @brief Construct an extended-precision complex value from two scalar expressions.
 *  @details Initialize the coordinates directly because TinyCC can miscompile
 *  calls that implicitly widen two doubles to long double arguments. */
#define datamunge_complex_long_make(real, imaginary) ((datamunge_complex_long){(real), (imaginary)})
/** @brief Return the extended-precision real coordinate. */
static inline long double datamunge_complex_long_re(datamunge_complex_long z) {
  return z.re;
}
/** @brief Return the extended-precision imaginary coordinate. */
static inline long double datamunge_complex_long_im(datamunge_complex_long z) {
  return z.im;
}
/** @brief Add two extended-precision complex values. */
static inline datamunge_complex_long datamunge_complex_long_add(
    datamunge_complex_long a,
    datamunge_complex_long b) {
  return datamunge_complex_long_make(a.re + b.re, a.im + b.im);
}
/** @brief Multiply two extended-precision complex values. */
static inline datamunge_complex_long datamunge_complex_long_mul(
    datamunge_complex_long a,
    datamunge_complex_long b) {
  return datamunge_complex_long_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
#endif

/** @brief Add a real scalar, preserving the imaginary coordinate even when it is negative zero. */
static inline datamunge_complex datamunge_complex_add_real(double scalar, datamunge_complex z) {
  return datamunge_complex_make(scalar + datamunge_complex_re(z), datamunge_complex_im(z));
}
/** @brief Divide both coordinates by a real scalar. */
static inline datamunge_complex datamunge_complex_div_real(datamunge_complex z, double scalar) {
  return datamunge_complex_make(datamunge_complex_re(z) / scalar, datamunge_complex_im(z) / scalar);
}
/** @brief Divide both extended-precision coordinates by a real scalar. */
static inline datamunge_complex_long datamunge_complex_long_div_real(
    datamunge_complex_long z,
    long double            scalar) {
  return datamunge_complex_long_make(
      datamunge_complex_long_re(z) / scalar, datamunge_complex_long_im(z) / scalar);
}

#endif
