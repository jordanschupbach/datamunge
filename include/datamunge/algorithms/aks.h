/** @file aks.h
 *  @brief The Agrawal-Kayal-Saxena primality test, step by step: multiplicative orders,
 *         totients, perfect powers, the modulus r, ring powers in (Z/n)[x]/(x^r - 1), and a
 *         trace of which step decides each n.
 *
 *  C++: datamunge/algorithms/aks.hpp wraps this API.
 *
 *  Reference: Agrawal, Kayal and Saxena (2004), PRIMES is in P, Annals of Mathematics 160.
 */
#ifndef DATAMUNGE_ALGORITHMS_AKS_H
#define DATAMUNGE_ALGORITHMS_AKS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief What each step of the AKS test found for one n; see datamunge_algorithms_aks_trace(). */
typedef struct datamunge_algorithms_AksTrace {
  uint64_t n;                   /**< The number tested. */
  bool is_prime;                /**< The verdict. */
  const char* decided_by;       /**< Static string: "n < 2", "perfect power", "small factor", "n <= r",
                                     "congruence fails", "all congruences hold" or "congruences not checked". */
  uint64_t power_base;          /**< b when n = b^e (perfect power), else 0. */
  int power_exponent;           /**< e when n = b^e (perfect power), else 0. */
  uint64_t r;                   /**< The modulus r (0 if not reached). */
  uint64_t order;               /**< ord_r(n) (0 if not reached). */
  uint64_t factor;              /**< A factor found by the gcd step, else 0. */
  uint64_t a_max;               /**< floor(sqrt(phi(r)) log2 n), the congruences required. */
  uint64_t congruences_checked; /**< Congruences evaluated before the verdict. */
  uint64_t witness_a;           /**< The first a whose congruence fails, else 0. */
} datamunge_algorithms_AksTrace;

/** @brief The least k >= 1 with n^k = 1 (mod r), or 0 when gcd(n, r) != 1.
 *  @param n The base.
 *  @param r The modulus.
 *  @param out Receives the order.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT
 *          ("multiplicative_order: r must be positive") when r is 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_multiplicative_order(uint64_t n, uint64_t r, uint64_t* out);

/** @brief Euler's totient phi(n) by trial division (phi(0) = 0).
 *  @param n The argument.
 *  @return phi(n). */
DATAMUNGE_C_API uint64_t datamunge_algorithms_euler_totient(uint64_t n);

/** @brief Largest-exponent perfect-power decomposition n = base^exponent with exponent >= 2,
 *         or (n, 1) when n is not a perfect power.
 *  @param n The argument.
 *  @param base Receives b.
 *  @param exponent Receives e. */
DATAMUNGE_C_API void datamunge_algorithms_perfect_power(uint64_t n, uint64_t* base, int* exponent);

/** @brief The AKS modulus: the least r with gcd(n, r) = 1 and ord_r(n) > (log2 n)^2, or the
 *         least r reaching n.
 *  @param n The number (at least 2).
 *  @param out Receives r.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("aks_r: n must be at least 2"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aks_r(uint64_t n, uint64_t* out);

/** @brief Coefficients c_0..c_{r-1} of (x + a)^n in (Z/n)[x]/(x^r - 1), by repeated squaring.
 *  @param a The constant term.
 *  @param n The modulus and exponent (at least 2).
 *  @param r The ring degree (positive).
 *  @param out Receives r coefficients, allocated with datamunge_alloc(); release with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("aks_power: n must be at least 2",
 *          "aks_power: r must be positive"); DATAMUNGE_LENGTH_ERROR when r coefficients cannot
 *          be addressed; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aks_power(uint64_t a, uint64_t n, uint64_t r, uint64_t** out);

/** @brief Whether (x + a)^n = x^n + a in (Z/n)[x]/(x^r - 1).
 *  @param n The modulus (at least 2).
 *  @param r The ring degree (positive).
 *  @param a The constant term.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_aks_power(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aks_congruence_holds(uint64_t n, uint64_t r, uint64_t a,
                                                                           bool* out);

/** @brief Runs the AKS test on @p n and records how it reached its verdict.
 *  @param n The number to test.
 *  @param check_congruences If false, stop before the congruence step ("congruences not checked").
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR / DATAMUNGE_NO_MEMORY from the ring powers. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aks_trace(uint64_t n, bool check_congruences,
                                                                datamunge_algorithms_AksTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_AKS_H */
