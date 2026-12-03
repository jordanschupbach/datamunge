/** @file miller_rabin.h
 *  @brief Deterministic uint64 primality and traced strong probable-prime rounds.
 *
 *  C++: datamunge/algorithms/miller_rabin.hpp wraps this API (datamunge::algorithms::is_probable_prime,
 *  is_strong_probable_prime_base, miller_rabin_round_trace).
 *
 *  References: Rabin (1980), doi:10.1016/0022-314X(80)90084-0; Sorenson and Webster (2017),
 *  doi:10.1090/mcom/3134.
 */
#ifndef DATAMUNGE_ALGORITHMS_MILLER_RABIN_H
#define DATAMUNGE_ALGORITHMS_MILLER_RABIN_H

#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One strong probable-prime round (C++ MillerRabinRoundTrace).
 *
 *  Early guards leave d, s, powering and residues zero/empty. */
typedef struct datamunge_algorithms_MillerRabinRoundTrace {
  uint64_t n;            /**< Original candidate. */
  uint64_t base;         /**< Original unreduced base. */
  uint64_t reduced_base; /**< Base modulo n for odd n >= 3; otherwise zero. */
  uint64_t d;            /**< Odd part of n-1 when powering occurs; otherwise zero. */
  unsigned s;            /**< Factor-of-two exponent when powering occurs; otherwise zero. */
  bool passed;           /**< Round outcome. */
  bool powered;          /**< Whether @ref powering holds a trace. */
  datamunge_algorithms_ModPowTrace powering; /**< Modular-power trace of a^d mod n (zeroed when not powered). */
  uint64_t residues[64]; /**< Initial residue and successive tested squares. */
  size_t residue_count;  /**< Number of residues (at most s). */
} datamunge_algorithms_MillerRabinRoundTrace;

/** @brief Deterministic primality for the full uint64 range (twelve prime bases). */
DATAMUNGE_C_API bool datamunge_algorithms_is_probable_prime(uint64_t n);

/** @brief One strong probable-prime round of @p n to base @p a (a base divisible by n passes). */
DATAMUNGE_C_API bool datamunge_algorithms_is_strong_probable_prime_base(uint64_t n, uint64_t a);

/** @brief Captures one strong round into @p out.
 *  @param max_entries Upper-bound record cap (bit width of d plus s); zero disables.
 *  @return DATAMUNGE_LENGTH_ERROR "miller_rabin_round_trace: record bound exceeded" when the bound
 *          exceeds a nonzero cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_miller_rabin_round_trace(
    uint64_t n, uint64_t a, size_t max_entries, datamunge_algorithms_MillerRabinRoundTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MILLER_RABIN_H */
