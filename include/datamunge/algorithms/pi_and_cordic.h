/** @file pi_and_cordic.h
 *  @brief Hexadecimal digits of pi: Bailey-Borwein-Plouffe digit extraction and exact Machin digits.
 *
 *  Gauss-Legendre pi lives in gauss_legendre_pi.h, Chudnovsky in chudnovsky.h and CORDIC in cordic.hpp.
 *
 *  C++: datamunge/algorithms/pi_and_cordic.hpp wraps this API.
 *
 *  Reference: Bailey, Borwein and Plouffe (1997), On the rapid computation of various polylogarithmic
 *  constants, Math. Comp. 66(218), doi:10.1090/S0025-5718-97-00856-9.
 */
#ifndef DATAMUNGE_ALGORITHMS_PI_AND_CORDIC_H
#define DATAMUNGE_ALGORITHMS_PI_AND_CORDIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief The @p n-th hexadecimal digit of pi after the point (n = 0 gives 2), by BBP.
 *  @param n Zero-based digit index (not validated; use a non-negative n).
 *  @return The digit value in [0, 15]. */
DATAMUNGE_C_API int datamunge_algorithms_bbp_pi_hex_digit(int n);

/** @brief frac(16^n pi) by BBP.
 *  @param n Non-negative position.
 *  @param out Receives the fraction in [0, 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for n < 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bbp_pi_fraction(int n, double* out);

/** @brief @p count uppercase hex digits of pi from position @p n, by BBP.
 *  @param n Non-negative start position.
 *  @param count Digits, 1..12.
 *  @param out Receives count digits and a terminating NUL (at least 13 bytes).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bbp_pi_hex_digits(int n, int count, char* out);

/** @brief The first @p count exact uppercase hex digits of pi after the point (Machin's formula in
 *         fixed point).
 *  @param count Digits, 1..1000000.
 *  @param out Receives a NUL-terminated string; release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pi_hex_digits(int count, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PI_AND_CORDIC_H */
