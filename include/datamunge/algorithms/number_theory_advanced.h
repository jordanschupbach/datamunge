/** @file number_theory_advanced.h
 *  @brief AKS primality verdict (the traced test is in aks.h; Chakravala and Lenstra ECM have
 *         their own units).
 *
 *  C++: datamunge/algorithms/number_theory_advanced.hpp wraps this API (datamunge::algorithms::aks_is_prime).
 *
 *  Reference: Agrawal, Kayal and Saxena (2004), PRIMES is in P, doi:10.4007/annals.2004.160.781.
 */
#ifndef DATAMUNGE_ALGORITHMS_NUMBER_THEORY_ADVANCED_H
#define DATAMUNGE_ALGORITHMS_NUMBER_THEORY_ADVANCED_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Whether @p n is prime, by the full AKS test (datamunge_algorithms_aks_trace() with congruences).
 *  @return DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY from the ring powers. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_aks_is_prime(uint64_t n, bool* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NUMBER_THEORY_ADVANCED_H */
