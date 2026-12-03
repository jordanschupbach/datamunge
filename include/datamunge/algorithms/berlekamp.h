/** @file berlekamp.h
 *  @brief Berlekamp's root-finding algorithm (Berlekamp-Rabin) over GF(p).
 *
 *  Finds all roots in GF(p) of a polynomial by splitting gcd(f, x^p - x) with
 *  gcd(., (x + d)^((p-1)/2) - 1) for pseudo-random shifts d (xorshift64 from a seed).
 *  Polynomials are little-endian coefficient arrays (coefficient i multiplies x^i).
 *
 *  C++: datamunge/algorithms/berlekamp.hpp wraps this API.
 *
 *  Reference: Berlekamp (1970), Factoring polynomials over large finite fields, Math. Comp. 24.
 */
#ifndef DATAMUNGE_ALGORITHMS_BERLEKAMP_H
#define DATAMUNGE_ALGORITHMS_BERLEKAMP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Default shift seed of datamunge_algorithms_berlekamp_roots(). */
#define DATAMUNGE_ALGORITHMS_BERLEKAMP_SEED 0xC2B2AE3D27D4EB4FULL

/** @brief All roots in GF(p) (p an odd prime) of f, ascending.
 *  @param f Coefficients, little-endian (reduced mod p here).
 *  @param size Number of coefficients.
 *  @param p The prime.
 *  @param seed Seed of the random shifts.
 *  @param roots Receives the roots (datamunge_alloc; release with datamunge_free(); NULL when none).
 *  @param count Receives the number of roots.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("berlekamp_roots: p must be positive");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_berlekamp_roots(const int64_t* f, size_t size, int64_t p,
                                                                      uint64_t seed, int64_t** roots, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BERLEKAMP_H */
