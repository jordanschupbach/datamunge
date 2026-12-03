/** @file binary_gcd.h
 *  @brief Stein's unsigned 64-bit greatest common divisor and its canonical execution trace.
 *
 *  C++: datamunge/algorithms/binary_gcd.hpp wraps this API.
 *
 *  Reference: Stein (1967), Computational problems associated with Racah algebra,
 *  J. Comput. Phys. 1(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_BINARY_GCD_H
#define DATAMUNGE_ALGORITHMS_BINARY_GCD_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Upper bound on the subtraction steps of one trace: after the first step every step
 *         removes at least one bit from the 128 bits of the two operands. */
#define DATAMUNGE_ALGORITHMS_BINARY_GCD_MAX_STEPS 128

/** @brief One subtraction after removing twos and ordering the odd operands. */
typedef struct datamunge_algorithms_BinaryGcdStep {
  uint64_t smaller_odd;  /**< Smaller odd operand after the optional swap. */
  uint64_t larger_odd;   /**< Larger odd operand before subtraction. */
  uint64_t difference;   /**< larger_odd - smaller_odd; zero terminates the loop. */
  unsigned removed_twos; /**< Trailing zeros stripped from the incoming second operand. */
} datamunge_algorithms_BinaryGcdStep;

/** @brief Result and chronological subtraction states of the binary-GCD loop. */
typedef struct datamunge_algorithms_BinaryGcdTrace {
  uint64_t gcd;           /**< Greatest common divisor (gcd(0, 0) = 0). */
  unsigned common_twos;   /**< Shared power-of-two exponent (0 for zero inputs). */
  uint64_t initial_odd_a; /**< First operand without trailing zeros (0 for zero inputs). */
  datamunge_algorithms_BinaryGcdStep steps[DATAMUNGE_ALGORITHMS_BINARY_GCD_MAX_STEPS]; /**< The steps. */
  size_t step_count;      /**< Number of steps used (0 for zero inputs). */
} datamunge_algorithms_BinaryGcdTrace;

/** @brief Greatest common divisor by Stein's shifts and subtractions.
 *  @param a First operand.
 *  @param b Second operand.
 *  @return gcd(a, b); gcd(0, b) = b, gcd(a, 0) = a. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_binary_gcd(uint64_t a, uint64_t b);

/** @brief The same loop, recording every subtraction.
 *  @param a First operand.
 *  @param b Second operand.
 *  @param out Receives the trace. */
DATAMUNGE_C_API void datamunge_algorithms_binary_gcd_trace(uint64_t a, uint64_t b,
                                                           datamunge_algorithms_BinaryGcdTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BINARY_GCD_H */
