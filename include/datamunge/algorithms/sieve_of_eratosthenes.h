/** @file sieve_of_eratosthenes.h
 *  @brief Overflow-safe sieve of Eratosthenes with strike accounting and crossing histories.
 *
 *  C++: datamunge/algorithms/sieve_of_eratosthenes.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIEVE_OF_ERATOSTHENES_H
#define DATAMUNGE_ALGORITHMS_SIEVE_OF_ERATOSTHENES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Size, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_PrimeSieveOptions {
  uint64_t max_n;     /**< Inclusive bound (default 100000000). */
  size_t max_strikes; /**< Composite assignments including repeats (default 1000000000). */
  size_t max_records; /**< Captured prime stages and individual strikes (default 1000000). */
} datamunge_algorithms_PrimeSieveOptions;

/** @brief One crossing prime; its strikes are strikes[strikes_offset .. +strikes_size) of the run. */
typedef struct datamunge_algorithms_PrimeSieveStage {
  uint64_t prime;         /**< Crossing prime. */
  size_t strikes_offset;  /**< First strike in the run's strikes array. */
  size_t strikes_size;    /**< Number of visited multiples p*p, p*p+p, ... */
  size_t newly_composite; /**< Previously set bits cleared. */
} datamunge_algorithms_PrimeSieveStage;

/** @brief Mask, primes, work and optional history. Release with datamunge_algorithms_PrimeSieveRun_free(). */
typedef struct datamunge_algorithms_PrimeSieveRun {
  uint64_t* mask;                               /**< n+1 primality bits (bit i of word i/64); NULL below two. */
  size_t mask_size;                             /**< Number of bits (n+1), or zero below two. */
  uint64_t* primes;                             /**< Ascending primes up to n. */
  size_t primes_size;                           /**< Number of primes. */
  size_t strike_count;                          /**< Mark attempts, including repeats. */
  datamunge_algorithms_PrimeSieveStage* stages; /**< Crossing stages (trace only), else NULL. */
  size_t stages_size;                           /**< Number of stages. */
  uint64_t* strikes;                            /**< Concatenated strikes of all stages. */
  size_t strikes_size;                          /**< Total captured strikes. */
} datamunge_algorithms_PrimeSieveRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_PrimeSieveOptions datamunge_algorithms_PrimeSieveOptions_default(void) {
  datamunge_algorithms_PrimeSieveOptions o;
  o.max_n = 100000000;
  o.max_strikes = 1000000000;
  o.max_records = 1000000;
  return o;
}

/** @brief Whether bit i of a run's mask is set.
 *  @param run The run.
 *  @param i Index below mask_size.
 *  @return Whether i is prime. */
DATAMUNGE_C_INLINE bool datamunge_algorithms_PrimeSieveRun_is_prime(const datamunge_algorithms_PrimeSieveRun* run, size_t i) {
  return (run->mask[i / 64] >> (i % 64)) & 1u;
}

/** @brief Sieves 0..n.
 *  @param n Inclusive bound.
 *  @param options Policies.
 *  @param capture Nonzero to record crossing stages.
 *  @param out Receives the run; release with datamunge_algorithms_PrimeSieveRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("sieve: bound", "sieve: mask capacity", "sieve:
 *          strikes", "sieve: records"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prime_sieve_run(uint64_t n, datamunge_algorithms_PrimeSieveOptions options,
                                                                      int capture, datamunge_algorithms_PrimeSieveRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_PrimeSieveRun_free(datamunge_algorithms_PrimeSieveRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIEVE_OF_ERATOSTHENES_H */
