/** @file chinese_remainder.h
 *  @brief Generalized Chinese remainder theorem over int64 (moduli need not be coprime), merging one
 *         congruence at a time with the extended Euclidean algorithm in 128-bit arithmetic.
 *
 *  C++: datamunge/algorithms/chinese_remainder.hpp wraps this API (datamunge::algorithms::crt_normalize,
 *  crt_residue_satisfies, chinese_remainder, chinese_remainder_with_options, chinese_remainder_trace).
 *
 *  Uses the shared signed 128-bit integer representation.
 *
 *  Reference: D. E. Knuth (1997), The Art of Computer Programming, Vol. 2, 3rd ed., section 4.3.2.
 */
#ifndef DATAMUNGE_ALGORITHMS_CHINESE_REMAINDER_H
#define DATAMUNGE_ALGORITHMS_CHINESE_REMAINDER_H

#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Signed 128-bit integer used for intermediate CRT values. */
typedef datamunge_algorithms_int128 datamunge_algorithms_crt_wide;

/** @brief Solution x = remainder (mod modulus); the inconsistent sentinel is {false, 0, 0}. */
typedef struct datamunge_algorithms_CrtSolution {
  bool solvable;     /**< True for a solution. */
  int64_t remainder; /**< Canonical residue. */
  int64_t modulus;   /**< Positive lcm of the moduli. */
} datamunge_algorithms_CrtSolution;

/** @brief Outcome of a merge or a whole solve. */
typedef enum datamunge_algorithms_CrtStatus {
  DATAMUNGE_ALGORITHMS_CRT_UNPROCESSED = 0,  /**< Nothing attempted. */
  DATAMUNGE_ALGORITHMS_CRT_COMPLETE = 1,     /**< Compatible and representable. */
  DATAMUNGE_ALGORITHMS_CRT_INCONSISTENT = 2, /**< The gcd divisibility test failed. */
  DATAMUNGE_ALGORITHMS_CRT_OVERFLOW = 3      /**< Compatible, but the period exceeds INT64_MAX. */
} datamunge_algorithms_CrtStatus;

/** @brief Work limits (0 means unlimited). */
typedef struct datamunge_algorithms_CrtOptions {
  size_t max_merges;          /**< Maximum attempted merges. */
  size_t max_euclidean_steps; /**< Maximum Euclidean divisions over all merges. */
} datamunge_algorithms_CrtOptions;

/** @brief Work counts. */
typedef struct datamunge_algorithms_CrtWork {
  size_t validated_moduli;    /**< Moduli checked. */
  size_t attempted_merges;    /**< Merges attempted. */
  size_t completed_merges;    /**< Merges installed. */
  size_t euclidean_steps;     /**< Euclidean divisions. */
  size_t correction_products; /**< Correction products. */
  size_t period_products;     /**< Period products. */
  size_t residue_products;    /**< Residue products. */
} datamunge_algorithms_CrtWork;

/** @brief One merge attempt. */
typedef struct datamunge_algorithms_CrtMerge {
  size_t index;                               /**< Input position. */
  datamunge_algorithms_CrtSolution before;    /**< Prefix before the merge. */
  int64_t input_remainder;                    /**< Input residue. */
  int64_t input_modulus;                      /**< Input modulus. */
  int64_t normalized_remainder;               /**< Input residue in [0, input_modulus). */
  int64_t gcd;                                /**< gcd(before.modulus, input_modulus). */
  datamunge_algorithms_crt_wide bezout_first; /**< Bezout coefficient of before.modulus. */
  datamunge_algorithms_crt_wide bezout_second; /**< Bezout coefficient of input_modulus. */
  int64_t difference;                         /**< normalized_remainder - before.remainder. */
  int64_t reduced_modulus;                    /**< input_modulus / gcd. */
  datamunge_algorithms_crt_wide correction_product; /**< Correction product (compatible attempts). */
  int64_t multiplier;                         /**< Correction modulo reduced_modulus. */
  datamunge_algorithms_crt_wide candidate_remainder; /**< Merged residue (0 when inconsistent). */
  datamunge_algorithms_crt_wide candidate_modulus;   /**< Merged period (0 when inconsistent). */
  datamunge_algorithms_CrtStatus status;      /**< Outcome. */
  size_t euclidean_steps;                     /**< Divisions in this merge. */
} datamunge_algorithms_CrtMerge;

/** @brief Solve with merge records. Release with datamunge_algorithms_CrtTrace_free(). */
typedef struct datamunge_algorithms_CrtTrace {
  datamunge_algorithms_CrtStatus status;     /**< Whole-call outcome. */
  bool has_solution;                         /**< False only for overflow. */
  datamunge_algorithms_CrtSolution solution; /**< Verdict when has_solution. */
  datamunge_algorithms_CrtSolution prefix;   /**< Last installed congruence. */
  datamunge_algorithms_CrtMerge* steps;      /**< Merge records, including a failing last one. */
  size_t step_count;                         /**< Number of records. */
  datamunge_algorithms_CrtWork work;         /**< Work counts. */
} datamunge_algorithms_CrtTrace;

/** @brief Representative of @p value in [0, modulus).
 *  @param value Integer.
 *  @param modulus Positive modulus.
 *  @param out Receives the residue.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("CRT: normalization modulus must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crt_normalize(int64_t value, int64_t modulus, int64_t* out);

/** @brief Whether @p candidate satisfies every congruence.
 *  @param candidate Integer.
 *  @param remainders Residues.
 *  @param remainder_count Number of residues.
 *  @param moduli Moduli.
 *  @param modulus_count Number of moduli.
 *  @param out Receives the answer.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for unequal lengths or a nonpositive modulus. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crt_residue_satisfies(int64_t candidate, const int64_t* remainders,
                                                                            size_t remainder_count, const int64_t* moduli,
                                                                            size_t modulus_count, bool* out);

/** @brief Solves x = remainders[i] (mod moduli[i]) for all i.
 *  @param remainders Residues.
 *  @param remainder_count Number of residues.
 *  @param moduli Positive moduli.
 *  @param modulus_count Number of moduli.
 *  @param options Work limits.
 *  @param out Receives the solution or the inconsistent sentinel.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("chinese_remainder: remainders and moduli must have
 *          equal length", "chinese_remainder: every modulus must be strictly positive");
 *          DATAMUNGE_OVERFLOW ("chinese_remainder: compatible prefix period exceeds int64", "CRT: work
 *          counter overflow"); DATAMUNGE_LENGTH_ERROR ("CRT: attempted merge budget exhausted", "CRT:
 *          Euclidean division budget exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chinese_remainder(const int64_t* remainders, size_t remainder_count,
                                                                        const int64_t* moduli, size_t modulus_count,
                                                                        datamunge_algorithms_CrtOptions options,
                                                                        datamunge_algorithms_CrtSolution* out);

/** @brief Solves with merge records; period overflow is reported in the trace, not as an error.
 *  @param remainders Residues.
 *  @param remainder_count Number of residues.
 *  @param moduli Positive moduli.
 *  @param modulus_count Number of moduli.
 *  @param options Work limits.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_chinese_remainder() except period overflow, plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chinese_remainder_trace(const int64_t* remainders,
                                                                              size_t remainder_count, const int64_t* moduli,
                                                                              size_t modulus_count,
                                                                              datamunge_algorithms_CrtOptions options,
                                                                              datamunge_algorithms_CrtTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CrtTrace_free(datamunge_algorithms_CrtTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHINESE_REMAINDER_H */
