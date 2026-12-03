/** @file quadratic_sieve.h
 *  @brief Bounded word-sized quadratic sieve with optional capture of the smooth relations and
 *         square dependencies it actually used.
 *
 *  Factor base: 2 and the odd primes p <= B with (n | p) = 1; windows of Q(x) = x^2 - n for
 *  x >= ceil(sqrt(n)) are sieved at the Tonelli-Shanks roots; smooth relations are reduced
 *  incrementally over GF(2), and each dependency is tried as a congruence of squares.
 *
 *  C++: datamunge/algorithms/quadratic_sieve.hpp wraps this API (quadratic_sieve_run,
 *  quadratic_sieve_trace, quadratic_sieve).
 *
 *  Reference: C. Pomerance (1982), Analysis and comparison of some integer factoring algorithms.
 */
#ifndef DATAMUNGE_ALGORITHMS_QUADRATIC_SIEVE_H
#define DATAMUNGE_ALGORITHMS_QUADRATIC_SIEVE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Search and allocation policies (C++ QuadraticSieveOptions). */
typedef struct datamunge_algorithms_QuadraticSieveOptions {
  unsigned factor_base_bound; /**< 0: heuristic clamped to 60..6000; otherwise 2..6000. */
  size_t window_size;         /**< 0: 100 * base size + 3000; otherwise 1..1000000. */
  size_t max_windows;         /**< Maximum sieve windows (default 120, at most 1000000). */
  size_t max_sieve_values;    /**< Cumulative sieved values (default 10000000; 0 disables). */
  size_t max_trace_entries;   /**< Captured entries (default 1000000; 0 disables). */
} datamunge_algorithms_QuadraticSieveOptions;

/** @brief One accepted smooth relation (C++ QuadraticSieveRelation). */
typedef struct datamunge_algorithms_QuadraticSieveRelation {
  uint64_t x;            /**< x with Q = x^2 - n > 0. */
  unsigned* exponents;   /**< Exponents over the factor base. */
  size_t exponent_count; /**< Their number (the base size). */
  int pivot_column;      /**< New GF(2) pivot column, or -1 when the relation completed a dependency. */
} datamunge_algorithms_QuadraticSieveRelation;

/** @brief One square dependency and its factor attempt (C++ QuadraticSieveDependency). */
typedef struct datamunge_algorithms_QuadraticSieveDependency {
  size_t* members;     /**< Relation indices, ascending, including the completing relation. */
  size_t member_count; /**< Their number. */
  uint64_t X;          /**< Product of the members' x modulo n. */
  uint64_t Y;          /**< Product of the half-exponent prime powers modulo n. */
  uint64_t gcd;        /**< gcd(|X - Y|, n). */
} datamunge_algorithms_QuadraticSieveDependency;

/** @brief Result and work counters (C++ QuadraticSieveResult). Release with
 *         datamunge_algorithms_QuadraticSieveResult_free(). */
typedef struct datamunge_algorithms_QuadraticSieveResult {
  uint64_t factor;          /**< Nontrivial factor when found; otherwise n. */
  bool found;               /**< Whether 1 < factor < n divides n. */
  uint64_t* factor_base;    /**< Retained base (NULL for the even/square shortcuts). */
  size_t factor_base_size;  /**< Its size. */
  datamunge_algorithms_QuadraticSieveRelation* relations;      /**< Captured relations (trace only). */
  size_t relation_count;                                        /**< Their number. */
  datamunge_algorithms_QuadraticSieveDependency* dependencies; /**< Captured dependencies (trace only). */
  size_t dependency_count;                                      /**< Their number. */
  size_t windows;          /**< Sieve windows allocated. */
  size_t sieve_values;     /**< Q values allocated and sieved. */
  size_t smooth_relations; /**< Accepted fully smooth relations. */
  size_t divisions;        /**< Exact prime divisions (sieving and exponent reconstruction). */
  size_t xor_words;        /**< Parity and composition word XORs. */
  size_t dependency_tests; /**< Dependency gcd attempts. */
} datamunge_algorithms_QuadraticSieveResult;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_QuadraticSieveOptions datamunge_algorithms_QuadraticSieveOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_QuadraticSieveResult_free(datamunge_algorithms_QuadraticSieveResult* result);

/** @brief Attempts to factor @p n (no relation capture).
 *  @param n Integer, at least 2.
 *  @param options Policies (NULL means the defaults).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quadratic_sieve: invalid integer or hard
 *          policy"); DATAMUNGE_LENGTH_ERROR ("quadratic_sieve: sieve allocation policy");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quadratic_sieve_run(
    uint64_t n, const datamunge_algorithms_QuadraticSieveOptions* options,
    datamunge_algorithms_QuadraticSieveResult* out);

/** @brief As datamunge_algorithms_quadratic_sieve_run(), also capturing relations (exponent count + 2
 *         entries each) and dependencies (member count + 4 entries each, admitted first).
 *  @return Additionally DATAMUNGE_LENGTH_ERROR ("quadratic_sieve: history policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quadratic_sieve_trace(
    uint64_t n, const datamunge_algorithms_QuadraticSieveOptions* options,
    datamunge_algorithms_QuadraticSieveResult* out);

/** @brief The factor of datamunge_algorithms_quadratic_sieve_run() with default options.
 *  @return As datamunge_algorithms_quadratic_sieve_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quadratic_sieve(uint64_t n, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QUADRATIC_SIEVE_H */
