/** @file pollard_rho.h
 *  @brief Brent's variant of Pollard's rho factorization over the square-plus-c polynomial,
 *         complete factorization, work counters, optional histories and rho orbit walks.
 *
 *  split: n < 2 and primes return n, even n returns 2, otherwise constants c = 1, 2, ... are
 *  tried with batched gcds (up to 128 differences per gcd) and Brent's doubling radius; when the
 *  batch gcd equals n the saved block is revisited one step at a time. Complete factorization
 *  peels twos, then splits recursively with deterministic 64-bit Miller-Rabin primality.
 *
 *  C++: datamunge/algorithms/pollard_rho.hpp (pollard_rho_factor, pollard_rho_factor_run,
 *  pollard_rho_factor_trace, factorize, factorize_run, factorize_trace, rho_polynomial_walk)
 *  wraps this API.
 *
 *  References: Pollard (1975), A Monte Carlo method for factorization, BIT 15, 331-334;
 *  Brent (1980), An improved Monte Carlo factorization algorithm, BIT 20, 176-184.
 */
#ifndef DATAMUNGE_ALGORITHMS_POLLARD_RHO_H
#define DATAMUNGE_ALGORITHMS_POLLARD_RHO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Call site of a polynomial evaluation (values match RhoFactorPhase). */
typedef enum datamunge_algorithms_RhoFactorPhase {
  DATAMUNGE_ALGORITHMS_RHO_ADVANCE = 0, /**< Advance y by the radius. */
  DATAMUNGE_ALGORITHMS_RHO_BATCH = 1,   /**< Batched comparison step. */
  DATAMUNGE_ALGORITHMS_RHO_FALLBACK = 2 /**< Single-step revisit after gcd(q, n) = n. */
} datamunge_algorithms_RhoFactorPhase;

/** @brief Limits (zero disables a limit). */
typedef struct datamunge_algorithms_RhoFactorOptions {
  size_t max_evaluations;   /**< Polynomial calls over the whole call (default 10000000). */
  size_t max_trace_records; /**< Evaluation/gcd/split records (default 1000000). */
} datamunge_algorithms_RhoFactorOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_RhoFactorWork {
  size_t evaluations;      /**< Polynomial calls. */
  size_t batch_products;   /**< q <- q |x - y| products. */
  size_t gcd_calls;        /**< gcd calls. */
  size_t attempts;         /**< Constants c tried. */
  size_t radius_doublings; /**< Radius updates. */
  size_t primality_calls;  /**< Primality tests. */
  size_t peeled_twos;      /**< Factors of two removed. */
} datamunge_algorithms_RhoFactorWork;

/** @brief One polynomial evaluation. */
typedef struct datamunge_algorithms_RhoFactorEvaluation {
  uint64_t modulus;  /**< Composite being split. */
  uint64_t constant; /**< c. */
  uint64_t before;   /**< Input. */
  uint64_t after;    /**< (before^2 + c) mod modulus. */
  datamunge_algorithms_RhoFactorPhase phase; /**< Call site. */
} datamunge_algorithms_RhoFactorEvaluation;

/** @brief One gcd. */
typedef struct datamunge_algorithms_RhoFactorGcd {
  uint64_t modulus;  /**< Composite being split. */
  uint64_t constant; /**< c. */
  uint64_t x;        /**< Saved comparison point. */
  uint64_t y;        /**< Current cursor. */
  uint64_t product;  /**< Batch q, or |x - y| for fallback. */
  uint64_t divisor;  /**< gcd(product, modulus). */
  uint64_t steps;    /**< Batch length, one for fallback. */
  bool fallback;     /**< Single-step revisit. */
} datamunge_algorithms_RhoFactorGcd;

/** @brief One recursive split. */
typedef struct datamunge_algorithms_RhoFactorSplit {
  uint64_t composite; /**< Split integer. */
  uint64_t divisor;   /**< Proper divisor found. */
} datamunge_algorithms_RhoFactorSplit;

/** @brief Recorded history (capture only). */
typedef struct datamunge_algorithms_RhoFactorHistory {
  datamunge_algorithms_RhoFactorEvaluation* evaluations; /**< Evaluations in order. */
  size_t evaluation_count;                               /**< Number of evaluations. */
  datamunge_algorithms_RhoFactorGcd* gcds;               /**< Gcds in order. */
  size_t gcd_count;                                      /**< Number of gcds. */
  datamunge_algorithms_RhoFactorSplit* splits;           /**< Recursive splits (factorization only). */
  size_t split_count;                                    /**< Number of splits. */
} datamunge_algorithms_RhoFactorHistory;

/** @brief Single split result. Release with datamunge_algorithms_RhoFactorTrace_free(). */
typedef struct datamunge_algorithms_RhoFactorTrace {
  uint64_t factor;                              /**< Proper divisor, or n for primes and n < 2. */
  datamunge_algorithms_RhoFactorWork work;      /**< Work counters. */
  datamunge_algorithms_RhoFactorHistory history; /**< History (empty without capture). */
} datamunge_algorithms_RhoFactorTrace;

/** @brief Complete factorization. Release with datamunge_algorithms_FactorizationTrace_free(). */
typedef struct datamunge_algorithms_FactorizationTrace {
  uint64_t* factors;                            /**< Ascending primes with multiplicity. */
  size_t factor_count;                          /**< Number of factors (0 for n = 1). */
  datamunge_algorithms_RhoFactorWork work;      /**< Work counters over the whole factorization. */
  datamunge_algorithms_RhoFactorHistory history; /**< History (empty without capture). */
} datamunge_algorithms_FactorizationTrace;

/** @brief A rho orbit and its first projected repeat. Release with datamunge_algorithms_RhoPolynomialWalk_free(). */
typedef struct datamunge_algorithms_RhoPolynomialWalk {
  uint64_t* states;    /**< Full-modulus states (count values). */
  uint64_t* projected; /**< States modulo the projection (count values). */
  size_t count;        /**< Number of states. */
  bool repeated;       /**< Whether a projected residue repeated. */
  size_t cycle_head;   /**< First occurrence of the first repeated residue. */
  size_t period;       /**< Repeat index minus cycle_head. */
} datamunge_algorithms_RhoPolynomialWalk;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_RhoFactorOptions datamunge_algorithms_RhoFactorOptions_default(void);
/** @brief Releases a split trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_RhoFactorTrace_free(datamunge_algorithms_RhoFactorTrace* t);
/** @brief Releases a factorization and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FactorizationTrace_free(datamunge_algorithms_FactorizationTrace* t);
/** @brief Releases a walk and zeroes it (NULL is ignored). @param w The walk. */
DATAMUNGE_C_API void datamunge_algorithms_RhoPolynomialWalk_free(datamunge_algorithms_RhoPolynomialWalk* w);

/** @brief One Brent split.
 *  @param n Integer to split.  @param options Limits (NULL = defaults).
 *  @param capture Whether to record evaluations and gcds.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("rho evaluation policy", "rho history policy");
 *          DATAMUNGE_OVERFLOW ("rho counter range", "rho radius cannot advance");
 *          DATAMUNGE_RUNTIME_ERROR ("rho exhausted native constants"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_factor_trace(
    uint64_t n, const datamunge_algorithms_RhoFactorOptions* options, bool capture,
    datamunge_algorithms_RhoFactorTrace* out);

/** @brief Complete prime factorization.
 *  @param n Positive integer.  @param options Limits (NULL = defaults).
 *  @param capture Whether to record evaluations, gcds and splits.
 *  @param out Receives the factorization (zeroed on failure).
 *  @return As datamunge_algorithms_pollard_rho_factor_trace(); DATAMUNGE_INVALID_ARGUMENT
 *          ("factorize: zero has no prime factorization"); DATAMUNGE_RUNTIME_ERROR ("rho
 *          proper-split invariant"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_factorize_trace(uint64_t n,
                                                                      const datamunge_algorithms_RhoFactorOptions* options,
                                                                      bool capture,
                                                                      datamunge_algorithms_FactorizationTrace* out);

/** @brief Walks x <- (x^2 + c) mod n from start for count states and finds the first repeat
 *         modulo the projection.
 *  @param n Modulus, at least 2.  @param c Constant (reduced mod n).  @param start Start (reduced).
 *  @param count Number of states.  @param projection Divisor of n, at least 2 (0 means n).
 *  @param max_entries Cap on 2 * count (C++ default 1000000); zero disables it.
 *  @param out Receives the walk (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rho orbit modulus >=2 required", "rho
 *          orbit projection must divide modulus"); DATAMUNGE_LENGTH_ERROR ("rho orbit history
 *          policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rho_polynomial_walk(uint64_t n, uint64_t c, uint64_t start,
                                                                          size_t count, uint64_t projection,
                                                                          size_t max_entries,
                                                                          datamunge_algorithms_RhoPolynomialWalk* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POLLARD_RHO_H */
