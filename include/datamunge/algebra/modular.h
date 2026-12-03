/** @file modular.h
 *  @brief Modular arithmetic on doubles holding exact integers: power, inverse and the Chinese
 *         Remainder Theorem.
 *
 *  Arguments are rounded to the nearest 64-bit integer (llround); results are exact while the
 *  moduli stay below 2^53 (larger moduli can overflow the 64-bit intermediates).
 *
 *  C++: datamunge/algebra/modular.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGEBRA_MODULAR_H
#define DATAMUNGE_ALGEBRA_MODULAR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Rounds @p v to the nearest 64-bit integer (llround). */
DATAMUNGE_C_INLINE int64_t datamunge_algebra_to_integer(double v) { return (int64_t)llround(v); }

/** @brief (base ^ exponent) mod modulus by binary exponentiation, in [0, modulus).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("modulus must be positive", "exponent must
 *          be nonnegative"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_mod_pow(double base, double exponent, double modulus,
                                                           double* out);

/** @brief Multiplicative inverse of @p a modulo @p m (extended Euclid), in [0, m).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("modulus must be positive", "a has no
 *          inverse mod m (gcd(a, m) != 1)"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_mod_inverse(double a, double m, double* out);

/** @brief The unique x in [0, product of moduli) with x = remainders[i] (mod moduli[i]) for all i.
 *  @param remainders Remainders.  @param remainder_count Their number.
 *  @param moduli Pairwise-coprime positive moduli.  @param modulus_count Their number (equal, nonzero).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("remainders/moduli must be the same nonzero
 *          size", "moduli must be positive", "combined modulus exceeds exact double range (2^53)",
 *          or the mod_inverse message for moduli that are not coprime). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_crt(const double* remainders, size_t remainder_count,
                                                       const double* moduli, size_t modulus_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_MODULAR_H */
