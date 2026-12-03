/** @file approximate_counting.h
 *  @brief Morris's approximate counting: a register holding an exponent c that is bumped with
 *         probability base^-c per event, estimating the count as (base^c - 1) / (base - 1).
 *
 *  Coin flips draw from a datamunge_random_Source with datamunge_random_uniform01() (one raw
 *  word per draw).
 *
 *  C++: datamunge/algorithms/approximate_counting.hpp wraps this API (MorrisCounter,
 *  morris_variance, morris_exponent_pmf).
 *
 *  Reference: Morris (1978), Counting large numbers of events in small registers, CACM 21(10).
 */
#ifndef DATAMUNGE_ALGORITHMS_APPROXIMATE_COUNTING_H
#define DATAMUNGE_ALGORITHMS_APPROXIMATE_COUNTING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A Morris counter (plain value). */
typedef struct datamunge_algorithms_MorrisCounter {
  double base;     /**< The base a > 1. */
  double exponent; /**< The stored exponent c (a whole number). */
} datamunge_algorithms_MorrisCounter;

/** @brief Initializes a counter with exponent 0.
 *  @param counter The counter.
 *  @param base The base (must be > 1).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("MorrisCounter: base must be greater than 1"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MorrisCounter_init(datamunge_algorithms_MorrisCounter* counter,
                                                                         double base);

/** @brief Processes one event: increments the exponent with probability base^-c.
 *  @param counter The counter.
 *  @param source Random source (one draw).
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MorrisCounter_increment(datamunge_algorithms_MorrisCounter* counter,
                                                                              datamunge_random_Source* source);

/** @brief Processes @p events events at once by drawing geometric waiting times (one draw per
 *         increment while base^-c < 1).
 *  @param counter The counter.
 *  @param events Number of events.
 *  @param source Random source.
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MorrisCounter_add(datamunge_algorithms_MorrisCounter* counter,
                                                                        uint64_t events, datamunge_random_Source* source);

/** @brief Bits needed to store the exponent, ceil(log2(c + 1)) (0 for c = 0).
 *  @param counter The counter.
 *  @return The register width. */
DATAMUNGE_C_API int datamunge_algorithms_MorrisCounter_register_bits(const datamunge_algorithms_MorrisCounter* counter);

/** @brief Unbiased count estimate (a^c - 1) / (a - 1) (2^c - 1 for base 2).
 *  @param counter The counter.
 *  @return The estimate. */
DATAMUNGE_C_API double datamunge_algorithms_MorrisCounter_estimate(const datamunge_algorithms_MorrisCounter* counter);

/** @brief Exact variance of the estimate after @p n events, (a - 1) n (n - 1) / 2.
 *  @param n Number of events.
 *  @param base The base.
 *  @return The variance. */
DATAMUNGE_C_API double datamunge_algorithms_morris_variance(double n, double base);

/** @brief Exact distribution of the exponent after @p n events (mass above max_level is
 *         added to the last entry).
 *  @param n Number of events.
 *  @param base The base (> 1).
 *  @param max_level Largest exponent tracked.
 *  @param out Receives max_level + 1 probabilities, allocated with datamunge_alloc(); release
 *         with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("morris_exponent_pmf: base must be greater
 *          than 1"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_morris_exponent_pmf(uint64_t n, double base, size_t max_level,
                                                                          double** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_APPROXIMATE_COUNTING_H */
