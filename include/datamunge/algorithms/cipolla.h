/** @file cipolla.h
 *  @brief Checked full-uint64 prime modular square roots (Cipolla) with candidate and
 *         quadratic-extension traces.
 *
 *  C++: datamunge/algorithms/cipolla.hpp wraps this API (cipolla_sqrt, cipolla_sqrt_result,
 *  cipolla_sqrt_trace, cipolla_root_satisfies).
 *
 *  Reference: M. Cipolla (1903), Un metodo per la risoluzione della congruenza di secondo grado.
 */
#ifndef DATAMUNGE_ALGORITHMS_CIPOLLA_H
#define DATAMUNGE_ALGORITHMS_CIPOLLA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief x + y s in one call's quadratic extension. */
typedef struct datamunge_algorithms_CipollaElement {
  uint64_t x; /**< Coefficient of one. */
  uint64_t y; /**< Coefficient of s. */
} datamunge_algorithms_CipollaElement;

/** @brief Root verdict and both unsigned roots. */
typedef struct datamunge_algorithms_CipollaResult {
  bool exists;           /**< Whether a root exists. */
  uint64_t root;         /**< Unsigned root. */
  uint64_t other_root;   /**< p - root (root itself for zero or p = 2). */
  long long legacy_root; /**< Representable root for the signed API, or -1. */
} datamunge_algorithms_CipollaResult;

/** @brief Route through the solver (values match C++ CipollaPath). */
typedef enum datamunge_algorithms_CipollaPath {
  DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_UNPROCESSED = 0, /**< No solve has executed. */
  DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_BINARY_FIELD = 1, /**< Direct root in F_2. */
  DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_ZERO = 2,        /**< Direct zero root for an odd prime. */
  DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_NON_RESIDUE = 3, /**< No root (Euler's criterion). */
  DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_EXTENSION = 4    /**< Nonresidue search plus extension powering. */
} datamunge_algorithms_CipollaPath;

/** @brief Whole-call limits; zero is unlimited. */
typedef struct datamunge_algorithms_CipollaOptions {
  size_t max_candidates;         /**< Auxiliary candidates admitted. */
  size_t max_extension_products; /**< Pair multiplications/squares admitted. */
} datamunge_algorithms_CipollaOptions;

/** @brief One tested auxiliary value. */
typedef struct datamunge_algorithms_CipollaCandidate {
  uint64_t a;           /**< Candidate. */
  uint64_t w;           /**< a^2 - n mod p. */
  uint64_t euler_value; /**< Euler residue of w; p - 1 means a nonresidue. */
} datamunge_algorithms_CipollaCandidate;

/** @brief One right-to-left exponent bit. */
typedef struct datamunge_algorithms_CipollaPowerStep {
  uint64_t remaining_exponent;                      /**< Exponent before this bit. */
  datamunge_algorithms_CipollaElement result_before; /**< Accumulator before. */
  datamunge_algorithms_CipollaElement base_before;   /**< Base before the square. */
  bool multiplied;                                  /**< Whether the accumulator was multiplied. */
  datamunge_algorithms_CipollaElement result_after;  /**< Accumulator after. */
  datamunge_algorithms_CipollaElement base_after;    /**< Squared base. */
} datamunge_algorithms_CipollaPowerStep;

/** @brief Operation counts (primality internals excluded). */
typedef struct datamunge_algorithms_CipollaWork {
  size_t primality_checks;          /**< Primality-validator calls. */
  size_t residue_power_products;    /**< Products in the input Euler test. */
  size_t candidate_tests;           /**< Auxiliary candidates visited. */
  size_t candidate_squares;         /**< a*a products. */
  size_t candidate_power_products;  /**< Products in auxiliary Euler tests. */
  size_t extension_result_products; /**< Accumulator-by-base pair products. */
  size_t extension_base_squares;    /**< Pair base squares. */
  size_t extension_scalar_products; /**< Scalar products inside pair operations. */
  size_t verification_products;     /**< Final root-square checks. */
} datamunge_algorithms_CipollaWork;

/** @brief Full record of one solve. Release with datamunge_algorithms_CipollaTrace_free(). */
typedef struct datamunge_algorithms_CipollaTrace {
  uint64_t input_n;                                   /**< Original residue. */
  uint64_t normalized_n;                              /**< input_n mod prime. */
  uint64_t prime;                                     /**< Validated prime. */
  datamunge_algorithms_CipollaPath path;              /**< Route taken. */
  datamunge_algorithms_CipollaResult result;          /**< Roots. */
  uint64_t residue_euler;                             /**< Input Euler residue (0 when skipped). */
  uint64_t a;                                         /**< Accepted auxiliary value. */
  uint64_t w;                                         /**< Nonresidue a^2 - n. */
  datamunge_algorithms_CipollaElement final_element;  /**< Final pair. */
  datamunge_algorithms_CipollaCandidate* candidates;  /**< Tested candidates (library-allocated). */
  size_t candidate_count;                             /**< Their number. */
  datamunge_algorithms_CipollaPowerStep* steps;       /**< Exponent-bit steps (library-allocated). */
  size_t step_count;                                  /**< Their number. */
  datamunge_algorithms_CipollaWork work;              /**< Operation counts. */
} datamunge_algorithms_CipollaTrace;

/** @brief Releases the records of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_CipollaTrace_free(datamunge_algorithms_CipollaTrace* trace);

/** @brief Legacy signed root of n modulo prime p, or -1 for a nonresidue.
 *  @param n Residue.  @param p Prime.  @param out Receives the root.
 *  @return DATAMUNGE_INVALID_ARGUMENT if p is not prime; DATAMUNGE_OVERFLOW; DATAMUNGE_LOGIC_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cipolla_sqrt(uint64_t n, uint64_t p, long long* out);

/** @brief Both unsigned roots with optional work caps.
 *  @param n Residue.  @param p Prime.  @param options Caps.  @param out Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR (cap), DATAMUNGE_OVERFLOW or
 *          DATAMUNGE_LOGIC_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cipolla_sqrt_result(uint64_t n, uint64_t p,
                                                                          datamunge_algorithms_CipollaOptions options,
                                                                          datamunge_algorithms_CipollaResult* out);

/** @brief Solve and retain candidates and exponent-bit steps.
 *  @param n Residue.  @param p Prime.  @param options Caps.
 *  @param out Receives the trace (release with datamunge_algorithms_CipollaTrace_free()).
 *  @return As datamunge_algorithms_cipolla_sqrt_result(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cipolla_sqrt_trace(uint64_t n, uint64_t p,
                                                                         datamunge_algorithms_CipollaOptions options,
                                                                         datamunge_algorithms_CipollaTrace* out);

/** @brief Whether root^2 = n (mod p).
 *  @param n Residue.  @param p Prime.  @param root Candidate.  @param out Receives the verdict.
 *  @return DATAMUNGE_INVALID_ARGUMENT if p is not prime. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cipolla_root_satisfies(uint64_t n, uint64_t p, uint64_t root,
                                                                             bool* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CIPOLLA_H */
