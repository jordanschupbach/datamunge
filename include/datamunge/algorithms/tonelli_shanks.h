/** @file tonelli_shanks.h
 *  @brief Modular square roots modulo a prime by Tonelli-Shanks, with work counters and an
 *         optional refinement history.
 *
 *  The modulus is validated with the deterministic 64-bit Miller-Rabin test before any shortcut.
 *  Zero residues and p = 2 return directly; p = 3 (mod 4) uses n^((p+1)/4); otherwise the general
 *  two-adic refinement runs with the smallest quadratic non-residue z >= 2. The smaller root
 *  min(r, p - r) is returned.
 *
 *  C++: datamunge/algorithms/tonelli_shanks.hpp (tonelli_shanks, tonelli_shanks_run,
 *  tonelli_shanks_trace) wraps this API.
 *
 *  Reference: Shanks (1973), Five number-theoretic algorithms, Proc. Second Manitoba Conference
 *  on Numerical Mathematics, 51-70.
 */
#ifndef DATAMUNGE_ALGORITHMS_TONELLI_SHANKS_H
#define DATAMUNGE_ALGORITHMS_TONELLI_SHANKS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Residue verdict and smaller root. */
typedef struct datamunge_algorithms_ModSqrt {
  bool exists;   /**< Whether n is a square modulo p. */
  uint64_t root; /**< Smaller root; zero on no root or zero residue. */
} datamunge_algorithms_ModSqrt;

/** @brief Work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_TonelliOptions {
  size_t max_nonresidue_tests; /**< Auxiliary candidate tests (default 1000000). */
  size_t max_products;         /**< Root-kernel modular products (default 100000000). */
  size_t max_history_values;   /**< Candidate/refinement records plus copied squares (default 1000000). */
} datamunge_algorithms_TonelliOptions;

/** @brief One tested auxiliary candidate. */
typedef struct datamunge_algorithms_TonelliCandidate {
  uint64_t candidate; /**< Tested z. */
  uint64_t euler;     /**< z^((p-1)/2) mod p. */
} datamunge_algorithms_TonelliCandidate;

/** @brief One refinement; its square chain is squares[0..square_count) of the trace pool. */
typedef struct datamunge_algorithms_TonelliStep {
  uint64_t M_before;    /**< Two-adic exponent before the refinement. */
  uint64_t i;           /**< First exponent with t^(2^i) = 1. */
  size_t square_begin;  /**< First square in the run's squares pool. */
  size_t square_count;  /**< Initial t and each searched square through 1. */
  uint64_t b;           /**< Correction c^(2^(M-i-1)). */
  uint64_t c_after;     /**< b^2 mod p. */
  uint64_t t_after;     /**< t * c_after mod p. */
  uint64_t root_after;  /**< R * b mod p. */
} datamunge_algorithms_TonelliStep;

/** @brief Result, counters and optional history. Release with datamunge_algorithms_TonelliRun_free(). */
typedef struct datamunge_algorithms_TonelliRun {
  datamunge_algorithms_ModSqrt result;           /**< Verdict and smaller root. */
  uint64_t reduced;                              /**< n mod p. */
  uint64_t odd_part;                             /**< Odd Q in p - 1 = Q 2^S (general branch). */
  uint64_t twos;                                 /**< S (general branch). */
  uint64_t euler;                                /**< n^((p-1)/2), zero on the zero/p = 2 shortcuts. */
  uint64_t nonresidue;                           /**< Selected z (general branch). */
  size_t nonresidue_tests;                       /**< Sequential z tests. */
  size_t products;                               /**< Root-kernel modular products. */
  size_t refinements;                            /**< Completed refinements. */
  datamunge_algorithms_TonelliCandidate* candidates; /**< Auxiliary tests (trace only). */
  size_t candidate_count;                        /**< Number of candidates. */
  datamunge_algorithms_TonelliStep* steps;       /**< Refinements (trace only). */
  size_t step_count;                             /**< Number of steps. */
  uint64_t* squares;                             /**< Pooled square chains of all steps. */
  size_t square_count;                           /**< Pool size. */
} datamunge_algorithms_TonelliRun;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_TonelliOptions datamunge_algorithms_TonelliOptions_default(void);

/** @brief Releases a run's arrays and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_TonelliRun_free(datamunge_algorithms_TonelliRun* run);

/** @brief Square root of n modulo prime p.
 *  @param n Residue (reduced mod p).  @param p Prime modulus.
 *  @param options Limits (NULL means the defaults).
 *  @param capture Whether to record candidates and refinements.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Tonelli prime modulus required");
 *          DATAMUNGE_LENGTH_ERROR ("Tonelli products", "Tonelli auxiliary search",
 *          "Tonelli history"); DATAMUNGE_LOGIC_ERROR ("Tonelli refinement invariant");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tonelli_shanks_run(uint64_t n, uint64_t p,
                                                                         const datamunge_algorithms_TonelliOptions* options,
                                                                         bool capture,
                                                                         datamunge_algorithms_TonelliRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TONELLI_SHANKS_H */
