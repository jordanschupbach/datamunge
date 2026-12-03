/** @file quine_mccluskey.h
 *  @brief Exact two-level Boolean minimization: Quine-McCluskey prime generation, a coverage
 *         chart, essential primes and Petrick covering (petrick.h).
 *
 *  C++: datamunge/algorithms/quine_mccluskey.hpp wraps this API (datamunge::algorithms::quine_mccluskey,
 *  quine_mccluskey_run, quine_mccluskey_trace, implicant_to_string).
 *
 *  References: Quine (1952), doi:10.2307/2308219; McCluskey (1956), doi:10.1002/j.1538-7305.1956.tb03835.x.
 */
#ifndef DATAMUNGE_ALGORITHMS_QUINE_MCCLUSKEY_H
#define DATAMUNGE_ALGORITHMS_QUINE_MCCLUSKEY_H

#include <datamunge/algorithms/petrick.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Product term: bits fix the non-dashed positions; a mask bit is a dash. */
typedef struct datamunge_algorithms_Implicant {
  uint32_t bits; /**< Fixed values. */
  uint32_t mask; /**< Dashed positions. */
} datamunge_algorithms_Implicant;

/** @brief Policies (C++ QuineMcCluskeyOptions; defaults 16, 4096, 10000000, 1000000, 1000000 and the
 *  Petrick defaults; zero disables each size/work cap). */
typedef struct datamunge_algorithms_QuineMcCluskeyOptions {
  size_t max_variables;     /**< Variable count. */
  size_t max_terms;         /**< Input, working, generated and prime term counts. */
  size_t max_pair_tests;    /**< Cumulative merge pair tests. */
  size_t max_chart_entries; /**< Prime ids stored in the chart. */
  size_t max_trace_entries; /**< Round history entries. */
  datamunge_algorithms_PetrickOptions covering; /**< Petrick bounds. */
} datamunge_algorithms_QuineMcCluskeyOptions;

/** @brief Implicant array. */
typedef struct datamunge_algorithms_ImplicantList {
  datamunge_algorithms_Implicant* items; /**< Items. */
  size_t count;                          /**< Number of items. */
} datamunge_algorithms_ImplicantList;

/** @brief One merge round (trace only). */
typedef struct datamunge_algorithms_QuineMcCluskeyRound {
  datamunge_algorithms_ImplicantList terms;  /**< Deduplicated terms of this round. */
  unsigned char* used;                       /**< Per term: merged with another (terms.count entries). */
  datamunge_algorithms_ImplicantList next;   /**< Deduplicated next round. */
  datamunge_algorithms_ImplicantList primes; /**< Unmerged terms added to the primes. */
} datamunge_algorithms_QuineMcCluskeyRound;

/** @brief Minimization result and work. Release with datamunge_algorithms_QuineMcCluskeyRun_free(). */
typedef struct datamunge_algorithms_QuineMcCluskeyRun {
  datamunge_algorithms_ImplicantList prime_implicants; /**< Sorted distinct primes. */
  datamunge_algorithms_ImplicantList essential;        /**< Essential primes. */
  datamunge_algorithms_ImplicantList minimal_cover;    /**< Minimum terms, then literals. */
  uint32_t* minterms;    /**< Sorted unique required minterms. */
  size_t minterm_count;  /**< Number of minterms. */
  uint32_t* dontcares;   /**< Sorted unique optional minterms. */
  size_t dontcare_count; /**< Number of don't-cares. */
  datamunge_algorithms_PetrickTerms chart; /**< Covering prime ids per minterm (count = minterm_count). */
  datamunge_algorithms_QuineMcCluskeyRound* rounds; /**< Merge rounds (trace only). */
  size_t round_count;    /**< Number of rounds. */
  datamunge_algorithms_PetrickTrace covering; /**< Residual Petrick expansion (zeroed if not needed). */
  size_t pair_tests;     /**< Pair tests. */
  size_t merges;         /**< Successful merges. */
} datamunge_algorithms_QuineMcCluskeyRun;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_algorithms_QuineMcCluskeyOptions datamunge_algorithms_quine_mccluskey_default_options(void);

/** @brief Writes @p n characters (high bit first; '-', '0', '1') and a NUL into @p out (n + 1 bytes).
 *  @return DATAMUNGE_INVALID_ARGUMENT for n outside 0..32 or bits outside the domain. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_implicant_to_string(datamunge_algorithms_Implicant imp, int n,
                                                                          char* out);

/** @brief Minimizes the function of @p n variables with the given minterms and don't-cares.
 *  @param options NULL for the defaults.
 *  @param capture Nonzero to record merge rounds.
 *  @return DATAMUNGE_INVALID_ARGUMENT for n outside 0..32 or a minterm outside the domain,
 *          DATAMUNGE_LENGTH_ERROR for a policy or capacity, DATAMUNGE_RUNTIME_ERROR for an impossible
 *          chart, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quine_mccluskey_run(
    int n, const uint32_t* minterms, size_t minterm_count, const uint32_t* dontcares, size_t dontcare_count,
    const datamunge_algorithms_QuineMcCluskeyOptions* options, int capture,
    datamunge_algorithms_QuineMcCluskeyRun* out);

/** @brief Releases every owned member of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_QuineMcCluskeyRun_free(datamunge_algorithms_QuineMcCluskeyRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QUINE_MCCLUSKEY_H */
