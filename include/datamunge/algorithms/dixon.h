/** @file dixon.h
 *  @brief Dixon's random-squares factorization made deterministic: scan x = floor(sqrt(n))+1, ...
 *         for x^2 mod n smooth over the first base_size primes, eliminate exponent parities over
 *         GF(2), and test each congruence of squares for a proper divisor.
 *
 *  C++: datamunge/algorithms/dixon.hpp wraps this API (datamunge::algorithms::dixon_collect,
 *  dixon_factor_trace, dixon_factor).
 *
 *  Reference: J. D. Dixon (1981), Asymptotically Fast Factorization of Integers, Mathematics of
 *  Computation 36(153), 255-260.
 */
#ifndef DATAMUNGE_ALGORITHMS_DIXON_H
#define DATAMUNGE_ALGORITHMS_DIXON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One smooth relation x^2 = residue (mod n). Its exponents are
 *  collection.exponents[index*base_size .. +base_size). */
typedef struct datamunge_algorithms_DixonRelation {
  uint64_t x;       /**< Scanned integer. */
  uint64_t residue; /**< x*x mod n. */
  size_t offset;    /**< Offset from start. */
} datamunge_algorithms_DixonRelation;

/** @brief Collected relations. Release with datamunge_algorithms_DixonCollection_free(). */
typedef struct datamunge_algorithms_DixonCollection {
  uint64_t n;                                   /**< Modulus. */
  uint64_t start;                               /**< floor(sqrt(n))+1. */
  uint64_t* base;                               /**< First base_size primes. */
  size_t base_size;                             /**< Number of primes. */
  size_t scanned;                               /**< Candidates examined. */
  size_t zero_residues;                         /**< Candidates with x*x = 0 mod n. */
  datamunge_algorithms_DixonRelation* relations; /**< Relations in ascending x. */
  size_t relation_count;                        /**< Number of relations. */
  unsigned* exponents;                          /**< relation_count*base_size exponents. */
} datamunge_algorithms_DixonCollection;

/** @brief One tested dependency. Its relation indices are trace.dependency_indices[index_begin ..
 *  +index_count) and its exponent sums trace.exponent_sums[d*base_size .. +base_size). */
typedef struct datamunge_algorithms_DixonDependency {
  size_t index_begin; /**< First selected relation index in the pool. */
  size_t index_count; /**< Number of selected relations. */
  uint64_t X;         /**< Product of selected x mod n. */
  uint64_t Y;         /**< Product of primes to half the exponent sums mod n. */
  uint64_t gcd_minus; /**< gcd(|X-Y|, n). */
  uint64_t gcd_plus;  /**< gcd((X+Y) mod n, n). */
} datamunge_algorithms_DixonDependency;

/** @brief Collection, elimination and tested dependencies. Release with datamunge_algorithms_DixonTrace_free(). */
typedef struct datamunge_algorithms_DixonTrace {
  datamunge_algorithms_DixonCollection collection;     /**< Relations. */
  datamunge_algorithms_DixonDependency* dependencies;  /**< Tested zero rows (factor_trace only). */
  size_t dependency_count;                            /**< Number of dependencies. */
  size_t* dependency_indices;                         /**< Relation index pool. */
  uint64_t* exponent_sums;                            /**< dependency_count*base_size sums. */
  uint64_t factor;                                    /**< Proper divisor, or 0. */
  size_t rank;                                        /**< Rank of the parity matrix. */
  size_t row_xors;                                    /**< Row XORs. */
  size_t successful_divisions;                        /**< Prime divisions during collection. */
  size_t captured_cells;                              /**< Logical captured cells. */
} datamunge_algorithms_DixonTrace;

/** @brief Scans @p candidates integers from floor(sqrt(n))+1 for smooth squares.
 *  @param n Modulus (at least 2).
 *  @param base_size Number of primes (1..4096).
 *  @param candidates Window length.
 *  @param max_cells Cap on logical captured cells; zero disables it.
 *  @param out Receives the collection (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Dixon needs n>=2 and 1<=base_size<=4096");
 *          DATAMUNGE_OVERFLOW ("Dixon candidate endpoint overflow"); DATAMUNGE_LENGTH_ERROR ("Dixon capture
 *          cap exceeded", "Dixon count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dixon_collect(uint64_t n, int base_size, size_t candidates,
                                                                    size_t max_cells,
                                                                    datamunge_algorithms_DixonCollection* out);

/** @brief Releases a collection and zeroes it (NULL is ignored).
 *  @param collection The collection. */
DATAMUNGE_C_API void datamunge_algorithms_DixonCollection_free(datamunge_algorithms_DixonCollection* collection);

/** @brief Collects base_size+1 relations (within @p max_candidates), eliminates and tests dependencies.
 *  @param n Modulus.
 *  @param base_size Number of primes.
 *  @param max_candidates Window length.
 *  @param max_cells Cap on captured cells; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_dixon_collect(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dixon_factor_trace(uint64_t n, int base_size, size_t max_candidates,
                                                                         size_t max_cells,
                                                                         datamunge_algorithms_DixonTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DixonTrace_free(datamunge_algorithms_DixonTrace* trace);

/** @brief A proper divisor of @p n, or 0 (2000000 candidates, no history).
 *  @param n Modulus.
 *  @param base_size Number of primes.
 *  @param out Receives the divisor.
 *  @return As datamunge_algorithms_dixon_collect(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dixon_factor(uint64_t n, int base_size, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DIXON_H */
