/** @file lenstra_ecm.h
 *  @brief Bounded affine stage-1 Lenstra elliptic-curve factorization of unsigned 64-bit integers.
 *
 *  Small trial division by the primes up to 47, then random curves (xorshift64 stream) with
 *  prime-power scalar multiplication up to a smoothness bound; a non-invertible slope denominator
 *  reveals a factor. Also an affine addition primitive and a Hasse-interval smoothness study.
 *
 *  C++: datamunge/algorithms/lenstra_ecm.hpp wraps this API (datamunge::algorithms::ecm_add,
 *  lenstra_ecm, lenstra_ecm_analyze, lenstra_ecm_trace, ecm_hasse_smoothness).
 *
 *  Reference: H. W. Lenstra Jr. (1987), Factoring integers with elliptic curves, Annals of
 *  Mathematics 126(3), 649-673.
 */
#ifndef DATAMUNGE_ALGORITHMS_LENSTRA_ECM_H
#define DATAMUNGE_ALGORITHMS_LENSTRA_ECM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Search limits. */
typedef struct datamunge_algorithms_ECMOptions {
  uint32_t bound;    /**< Prime-power smoothness bound in [2, 1000000] (C++ default 300). */
  size_t max_curves; /**< Curve attempts in [0, 1000000] (C++ default 3000). */
} datamunge_algorithms_ECMOptions;

/** @brief Affine point or the identity. */
typedef struct datamunge_algorithms_ECMPoint {
  uint64_t x;    /**< x residue (0 for the identity). */
  uint64_t y;    /**< y residue (0 for the identity). */
  bool infinity; /**< Whether this is the identity. */
} datamunge_algorithms_ECMPoint;

/** @brief One affine addition. */
typedef struct datamunge_algorithms_ECMAddition {
  size_t curve;                         /**< Curve index (0 standalone). */
  datamunge_algorithms_ECMPoint left;   /**< First point. */
  datamunge_algorithms_ECMPoint right;  /**< Second point. */
  uint64_t numerator;                   /**< Slope numerator (0 if not evaluated). */
  uint64_t denominator;                 /**< Slope denominator (0 if not evaluated). */
  uint64_t gcd;                         /**< gcd(denominator, n) (0 if not evaluated). */
  uint64_t slope;                       /**< Slope when inverted. */
  bool evaluated;                       /**< Whether a denominator was evaluated. */
  bool inverted;                        /**< Whether it was inverted. */
  uint64_t factor;                      /**< Proper factor found, else 0. */
  datamunge_algorithms_ECMPoint result; /**< Sum (identity on a failed inverse). */
} datamunge_algorithms_ECMAddition;

/** @brief Work counters. */
typedef struct datamunge_algorithms_ECMWork {
  size_t trial_divisions;   /**< Small-prime checks. */
  size_t curves;            /**< Curves generated. */
  size_t discriminant_gcds; /**< Discriminant GCDs. */
  size_t singular_curves;   /**< Curves with discriminant GCD = n. */
  size_t multiplications;   /**< Prime-power scalar multiplications. */
  size_t additions;         /**< Point additions (shortcuts included). */
  size_t denominator_gcds;  /**< Slope-denominator GCDs. */
  size_t inversions;        /**< Modular inversions. */
} datamunge_algorithms_ECMWork;

/** @brief Search result. */
typedef struct datamunge_algorithms_ECMAnalysis {
  uint64_t n;                              /**< Input. */
  uint64_t seed;                           /**< Caller seed (0 maps to a fixed nonzero state). */
  datamunge_algorithms_ECMOptions options; /**< Limits. */
  uint64_t factor;                         /**< Proper factor on success, otherwise n. */
  bool proper;                             /**< Whether 1 < factor < n. */
  datamunge_algorithms_ECMWork work;       /**< Counters. */
} datamunge_algorithms_ECMAnalysis;

/** @brief One attempted curve y^2 = x^3 + a x + b. */
typedef struct datamunge_algorithms_ECMCurve {
  size_t index;                          /**< Attempt index. */
  datamunge_algorithms_ECMPoint initial; /**< Random start point. */
  uint64_t a;                            /**< Linear coefficient. */
  uint64_t b;                            /**< Constant fitted to the start point. */
  uint64_t discriminant_gcd;             /**< gcd(4a^3 + 27b^2, n). */
  uint64_t factor;                       /**< Proper factor found on this curve, else 0. */
  datamunge_algorithms_ECMPoint final;   /**< Point after the performed multiplications. */
} datamunge_algorithms_ECMCurve;

/** @brief Complete search. Release with datamunge_algorithms_ECMTrace_free(). */
typedef struct datamunge_algorithms_ECMTrace {
  datamunge_algorithms_ECMAnalysis analysis;      /**< Result and work. */
  uint64_t* prime_powers;                         /**< Stage-1 prime powers. */
  size_t prime_power_count;                       /**< Number of prime powers. */
  datamunge_algorithms_ECMCurve* curves;          /**< Completed curves. */
  size_t curve_count;                             /**< Number of curves. */
  datamunge_algorithms_ECMAddition* denominators; /**< Evaluated-denominator additions. */
  size_t denominator_count;                       /**< Number of such additions. */
  size_t captured_entries;                        /**< Logical record count. */
} datamunge_algorithms_ECMTrace;

/** @brief Hasse-interval smoothness counts. */
typedef struct datamunge_algorithms_ECMHasseStudy {
  uint32_t prime; /**< Prime p. */
  uint32_t bound; /**< Smoothness bound. */
  uint32_t lower; /**< p + 1 - floor(2 sqrt p). */
  uint32_t upper; /**< p + 1 + floor(2 sqrt p). */
  size_t smooth;  /**< B-smooth integers in [lower, upper]. */
  size_t total;   /**< Interval size. */
} datamunge_algorithms_ECMHasseStudy;

/** @brief Adds two points on y^2 = x^3 + a x + b mod n.
 *  @param n Modulus (at least 2).
 *  @param a Coefficient below n.
 *  @param b Coefficient below n.
 *  @param left First point (normalized, on the curve, or the identity).
 *  @param right Second point.
 *  @param out Receives the addition.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ECM modulus/coefficient range", "ECM normalized on-curve
 *          point required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ecm_add(uint64_t n, uint64_t a, uint64_t b,
                                                              datamunge_algorithms_ECMPoint left,
                                                              datamunge_algorithms_ECMPoint right,
                                                              datamunge_algorithms_ECMAddition* out);

/** @brief Bounded factor search.
 *  @param n Input.
 *  @param seed Curve stream seed (C++ default 0x243F6A8885A308D3).
 *  @param options Limits (C++ default {300, 3000}).
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ECM explicit search limits"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lenstra_ecm_analyze(uint64_t n, uint64_t seed,
                                                                          datamunge_algorithms_ECMOptions options,
                                                                          datamunge_algorithms_ECMAnalysis* out);

/** @brief Factor search with prime powers, curves and evaluated denominators recorded.
 *  @param n Input.
 *  @param seed Curve stream seed.
 *  @param options Limits.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_lenstra_ecm_analyze(), plus DATAMUNGE_LENGTH_ERROR ("ECM actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lenstra_ecm_trace(uint64_t n, uint64_t seed,
                                                                        datamunge_algorithms_ECMOptions options,
                                                                        size_t max_entries,
                                                                        datamunge_algorithms_ECMTrace* out);

/** @brief Counts B-smooth integers in the Hasse interval of a small prime.
 *  @param prime Prime in [2, 1000000].
 *  @param bound Bound in [2, 1000000].
 *  @param out Receives the study.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ECM small-prime interval domain", "ECM Hasse prime required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ecm_hasse_smoothness(uint32_t prime, uint32_t bound,
                                                                           datamunge_algorithms_ECMHasseStudy* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ECMTrace_free(datamunge_algorithms_ECMTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LENSTRA_ECM_H */
