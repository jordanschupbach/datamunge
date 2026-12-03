/** @file shamir_secret_sharing.h
 *  @brief Shamir secret sharing over a 64-bit prime field: polynomial evaluation at x = 1..n,
 *         Lagrange interpolation at zero, with counted modular products and optional histories.
 *
 *  The modulus is validated with the deterministic 64-bit Miller-Rabin test. Coefficients are
 *  supplied by the caller (no randomness here); inverses use Fermat powering p^(p-2).
 *
 *  C++: datamunge/algorithms/shamir_secret_sharing.hpp (shamir_split, shamir_combine and the
 *  _run/_trace variants, shamir_quadratic_completion) wraps this API.
 *
 *  Reference: Shamir (1979), How to share a secret, Communications of the ACM 22(11), 612-613,
 *  doi:10.1145/359168.359176.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHAMIR_SECRET_SHARING_H
#define DATAMUNGE_ALGORITHMS_SHAMIR_SECRET_SHARING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One share: a nonzero abscissa and the polynomial value there. */
typedef struct datamunge_algorithms_SecretShare {
  uint64_t x; /**< Coordinate in [1, prime). */
  uint64_t y; /**< Value in [0, prime). */
} datamunge_algorithms_SecretShare;

/** @brief Limits (zero disables a limit). */
typedef struct datamunge_algorithms_ShamirOptions {
  size_t max_shares;        /**< Split output or combine input count (default 1000000). */
  size_t max_coefficients;  /**< Nonconstant coefficients (default 1024). */
  size_t max_products;      /**< Modular products, including inverse powering (default 20000000). */
  size_t max_trace_entries; /**< Captured coefficients and records (default 1000000). */
} datamunge_algorithms_ShamirOptions;

/** @brief One accumulated polynomial term. */
typedef struct datamunge_algorithms_ShamirEvaluation {
  size_t share_index;   /**< Zero-based output share. */
  size_t degree;        /**< Positive term degree. */
  uint64_t power;       /**< x^degree mod prime. */
  uint64_t coefficient; /**< Supplied coefficient. */
  uint64_t before;      /**< Value before adding the term. */
  uint64_t term;        /**< coefficient * power mod prime. */
  uint64_t after;       /**< Value after adding the term. */
} datamunge_algorithms_ShamirEvaluation;

/** @brief Split output. Release with datamunge_algorithms_ShamirSplitRun_free(). */
typedef struct datamunge_algorithms_ShamirSplitRun {
  datamunge_algorithms_SecretShare* shares;     /**< Evaluations at x = 1..n. */
  size_t share_count;                           /**< n. */
  size_t modular_products;                      /**< Two per accumulated term. */
  uint64_t* coefficients;                       /**< Copied coefficients (capture only). */
  size_t coefficient_count;                     /**< Number of copied coefficients. */
  datamunge_algorithms_ShamirEvaluation* steps; /**< Evaluation records (capture only). */
  size_t step_count;                            /**< Number of records. */
} datamunge_algorithms_ShamirSplitRun;

/** @brief One Lagrange contribution. */
typedef struct datamunge_algorithms_ShamirTerm {
  size_t index;         /**< Share index. */
  uint64_t numerator;   /**< Product of the other abscissae. */
  uint64_t denominator; /**< Product of (other x - this x). */
  uint64_t inverse;     /**< Fermat inverse of the denominator. */
  uint64_t basis;       /**< numerator * inverse. */
  uint64_t term;        /**< y * basis. */
  uint64_t partial;     /**< Accumulated value. */
} datamunge_algorithms_ShamirTerm;

/** @brief Combine output. Release with datamunge_algorithms_ShamirCombineRun_free(). */
typedef struct datamunge_algorithms_ShamirCombineRun {
  uint64_t secret;                       /**< P(0). */
  size_t modular_products;               /**< Products including inverse powering. */
  size_t inverse_products;               /**< Products inside inverse powering. */
  datamunge_algorithms_ShamirTerm* terms; /**< Contribution records (capture only). */
  size_t term_count;                     /**< Number of records. */
} datamunge_algorithms_ShamirCombineRun;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_ShamirOptions datamunge_algorithms_ShamirOptions_default(void);
/** @brief Releases a split run and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_ShamirSplitRun_free(datamunge_algorithms_ShamirSplitRun* run);
/** @brief Releases a combine run and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_ShamirCombineRun_free(datamunge_algorithms_ShamirCombineRun* run);

/** @brief Evaluates secret + sum c[j] x^(j+1) at x = 1..n.
 *  @param secret Constant term in [0, prime).  @param n Share count (threshold <= n < prime).
 *  @param coeffs Nonconstant coefficients (each below prime).  @param coeff_count Their number.
 *  @param prime Prime modulus.  @param options Limits (NULL = defaults).
 *  @param capture Whether to copy coefficients and record every term.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Shamir: capacity/policy", "Shamir: term
 *          geometry", "Shamir: work geometry"); DATAMUNGE_INVALID_ARGUMENT ("Shamir:
 *          prime/threshold/secret", "Shamir: coefficient outside field"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shamir_split_run(uint64_t secret, unsigned n, const uint64_t* coeffs,
                                                                       size_t coeff_count, uint64_t prime,
                                                                       const datamunge_algorithms_ShamirOptions* options,
                                                                       bool capture,
                                                                       datamunge_algorithms_ShamirSplitRun* out);

/** @brief Interpolates P(0) through the shares.
 *  @param shares Distinct points.  @param count Their number (at least one).
 *  @param prime Prime modulus.  @param options Limits (NULL = defaults).
 *  @param capture Whether to record every contribution.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Shamir: capacity/policy");
 *          DATAMUNGE_INVALID_ARGUMENT ("Shamir: prime and nonempty observations required",
 *          "Shamir: invalid/duplicate field observation"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shamir_combine_run(const datamunge_algorithms_SecretShare* shares,
                                                                         size_t count, uint64_t prime,
                                                                         const datamunge_algorithms_ShamirOptions* options,
                                                                         bool capture,
                                                                         datamunge_algorithms_ShamirCombineRun* out);

/** @brief The (a1, a2) that make y = candidate + a1 x + a2 x^2 pass through two observed shares.
 *  @param observed Exactly two shares.  @param count Must be 2.
 *  @param candidate Hypothesised secret in [0, prime).  @param prime Prime modulus.
 *  @param out Receives a1 and a2.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Shamir completion: two observations and
 *          field candidate required", or a share validation message); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shamir_quadratic_completion(
    const datamunge_algorithms_SecretShare* observed, size_t count, uint64_t candidate, uint64_t prime, uint64_t out[2]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHAMIR_SECRET_SHARING_H */
