/** @file number_theory_more.h
 *  @brief Jacobi symbol, Selfridge parameters, Lucas sequences modulo n, (strong) Lucas
 *         probable-prime tests and the Baillie-PSW primality test.
 *
 *  C++: datamunge/algorithms/number_theory_more.hpp wraps this API (baillie_psw, jacobi_symbol,
 *  selfridge_parameters, lucas_sequence_mod, lucas_probable_prime, strong_lucas_probable_prime).
 *
 *  Reference: R. Baillie and S. S. Wagstaff Jr. (1980), Lucas pseudoprimes, Math. Comp. 35,
 *  1391-1417.
 */
#ifndef DATAMUNGE_ALGORITHMS_NUMBER_THEORY_MORE_H
#define DATAMUNGE_ALGORITHMS_NUMBER_THEORY_MORE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Selfridge's method-A parameters (C++ SelfridgeParameters). */
typedef struct datamunge_algorithms_SelfridgeParameters {
  long long D;         /**< First of 5, -7, 9, -11, ... with (D/n) = -1 (0 for a square). */
  long long P;         /**< Always 1. */
  long long Q;         /**< (1 - D) / 4 (0 for a square). */
  bool perfect_square; /**< Whether n is a perfect square. */
} datamunge_algorithms_SelfridgeParameters;

/** @brief Lucas sequence terms modulo n (C++ LucasTerms). */
typedef struct datamunge_algorithms_LucasTerms {
  uint64_t U;  /**< U_k mod n. */
  uint64_t V;  /**< V_k mod n. */
  uint64_t Qk; /**< Q^k mod n. */
} datamunge_algorithms_LucasTerms;

/** @brief Baillie-PSW: trial division by primes to 37, strong base-2 Miller-Rabin, strong Lucas.
 *  @param n Integer.  @return Whether n is a probable prime (exact below 2^64). */
DATAMUNGE_C_API bool datamunge_algorithms_baillie_psw(uint64_t n);

/** @brief Jacobi symbol (a/n).
 *  @param a Numerator.  @param n Odd positive modulus.  @param out Receives -1, 0 or 1.
 *  @return DATAMUNGE_INVALID_ARGUMENT "jacobi_symbol: n must be odd and positive". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jacobi_symbol(long long a, uint64_t n, int* out);

/** @brief Selfridge's parameters for odd n >= 3.
 *  @param n Odd integer.  @param out Receives the parameters.
 *  @return DATAMUNGE_INVALID_ARGUMENT "selfridge_parameters: n must be odd and at least 3". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_selfridge_parameters(
    uint64_t n, datamunge_algorithms_SelfridgeParameters* out);

/** @brief U_k, V_k and Q^k modulo the odd n by binary doubling.
 *  @param k Index.  @param P Parameter P.  @param Q Parameter Q.  @param n Odd modulus.
 *  @param out Receives the terms (all zero for n = 1).
 *  @return DATAMUNGE_INVALID_ARGUMENT "lucas_sequence_mod: n must be odd". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lucas_sequence_mod(uint64_t k, long long P, long long Q,
                                                                         uint64_t n,
                                                                         datamunge_algorithms_LucasTerms* out);

/** @brief Lucas probable-prime test with Selfridge's parameters (U_{n+1} = 0 mod n).
 *  @param n Integer.  @return Whether n passes. */
DATAMUNGE_C_API bool datamunge_algorithms_lucas_probable_prime(uint64_t n);

/** @brief Strong Lucas probable-prime test with Selfridge's parameters.
 *
 *  For n = 2^64 - 1, where n + 1 wraps to zero (an endless loop in the original C++), the
 *  result is false.
 *  @param n Integer.  @return Whether n passes. */
DATAMUNGE_C_API bool datamunge_algorithms_strong_lucas_probable_prime(uint64_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NUMBER_THEORY_MORE_H */
