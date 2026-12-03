/** @file primality.h
 *  @brief Seeded Fermat probable-prime test, single-base checks and base censuses.
 *
 *  Bases are drawn as 2 + splitmix64(state) mod (n - 3) from a private SplitMix64 state that
 *  starts at the seed, so a seed reproduces the same bases everywhere. Passing every round is
 *  not a primality proof (Carmichael numbers pass for every coprime base).
 *
 *  C++: datamunge/algorithms/primality.hpp (fermat_probable_prime, fermat_base_test,
 *  fermat_probable_prime_work, fermat_probable_prime_trace, fermat_base_census,
 *  fermat_primality_stop_name) wraps this API.
 *
 *  Reference: Crandall and Pomerance (2005), Prime Numbers: A Computational Perspective,
 *  Section 3.4.
 */
#ifndef DATAMUNGE_ALGORITHMS_PRIMALITY_H
#define DATAMUNGE_ALGORITHMS_PRIMALITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Termination branch of the seeded Fermat test (values match FermatPrimalityStop). */
typedef enum datamunge_algorithms_FermatPrimalityStop {
  DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_BELOW_TWO = 0,   /**< Zero or one: not prime. */
  DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_SMALL_PRIME = 1, /**< Two or three. */
  DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_EVEN = 2,        /**< Even input above two. */
  DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_WITNESS = 3,     /**< A base failed the congruence. */
  DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_ROUND_LIMIT = 4  /**< All rounds passed (no proof). */
} datamunge_algorithms_FermatPrimalityStop;

/** @brief One base check. */
typedef struct datamunge_algorithms_FermatBaseResult {
  uint64_t n;              /**< Modulus (at least two). */
  uint64_t base;           /**< Base in [1, n). */
  uint64_t common_divisor; /**< gcd(base, n). */
  uint64_t residue;        /**< base^(n-1) mod n. */
  bool passes;             /**< Whether the residue is one. */
} datamunge_algorithms_FermatBaseResult;

/** @brief Result of a seeded run. */
typedef struct datamunge_algorithms_FermatPrimalityOutcome {
  uint64_t n;             /**< Input. */
  uint64_t seed;          /**< SplitMix64 seed. */
  int requested_rounds;   /**< Positive requested rounds. */
  int completed_rounds;   /**< Congruences tested, including a failing one. */
  bool probable_prime;    /**< Verdict. */
  datamunge_algorithms_FermatPrimalityStop stop; /**< Termination branch. */
  uint64_t last_base;     /**< Last base, or zero for a filter. */
  uint64_t last_gcd;      /**< Last gcd, or zero for a filter. */
  uint64_t last_residue;  /**< Last residue, or zero for a filter. */
} datamunge_algorithms_FermatPrimalityOutcome;

/** @brief Outcome plus every tested base. Release with datamunge_algorithms_FermatPrimalityTrace_free(). */
typedef struct datamunge_algorithms_FermatPrimalityTrace {
  datamunge_algorithms_FermatPrimalityOutcome outcome; /**< Verdict. */
  datamunge_algorithms_FermatBaseResult* rows;         /**< Tested bases in order. */
  size_t row_count;                                    /**< Number of rows. */
  size_t captured_entries;                             /**< Admitted rows. */
} datamunge_algorithms_FermatPrimalityTrace;

/** @brief Counts over a base interval. */
typedef struct datamunge_algorithms_FermatBaseCensus {
  uint64_t n;       /**< Modulus. */
  uint64_t first;   /**< Inclusive lower base. */
  uint64_t last;    /**< Exclusive upper base. */
  uint64_t total;   /**< Bases tested. */
  uint64_t coprime; /**< Bases coprime to n. */
  uint64_t passes;  /**< Bases with residue one. */
} datamunge_algorithms_FermatBaseCensus;

/** @brief Releases a trace's rows and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FermatPrimalityTrace_free(datamunge_algorithms_FermatPrimalityTrace* trace);

/** @brief Tests one base.
 *  @param n Modulus, at least two.  @param base Base in [1, n).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fermat base requires n>=2 and 1<=base<n"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_base_test(uint64_t n, uint64_t base,
                                                                       datamunge_algorithms_FermatBaseResult* out);

/** @brief Seeded Fermat test.
 *  @param n Candidate.  @param rounds Positive round count (C++ default 20).
 *  @param seed SplitMix64 seed (C++ default 0x9E3779B97F4A7C15).
 *  @param out Receives the outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fermat primality rounds must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_probable_prime_work(
    uint64_t n, int rounds, uint64_t seed, datamunge_algorithms_FermatPrimalityOutcome* out);

/** @brief Seeded Fermat test recording every tested base.
 *  @param n Candidate.  @param rounds Positive round count.  @param seed SplitMix64 seed.
 *  @param max_entries Row cap (C++ default 1000000); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As the work call; DATAMUNGE_LENGTH_ERROR ("Fermat primality capture record limit
 *          exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_probable_prime_trace(
    uint64_t n, int rounds, uint64_t seed, size_t max_entries, datamunge_algorithms_FermatPrimalityTrace* out);

/** @brief Counts coprime and passing bases in [first, last).
 *  @param n Modulus.  @param first Inclusive lower base.  @param last Exclusive upper base.
 *  @param max_bases Work cap (C++ default 1000000); zero disables it.
 *  @param out Receives the census.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fermat census requires n>=2 and
 *          1<=first<=last<=n"); DATAMUNGE_LENGTH_ERROR ("Fermat census work limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fermat_base_census(uint64_t n, uint64_t first, uint64_t last,
                                                                         uint64_t max_bases,
                                                                         datamunge_algorithms_FermatBaseCensus* out);

/** @brief Stable name of a stop reason ("below two", "small prime", "even", "witness",
 *         "rounds passed", or "unknown").
 *  @param stop The reason.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_fermat_primality_stop_name(datamunge_algorithms_FermatPrimalityStop stop);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PRIMALITY_H */
