/** @file lucas_primality.h
 *  @brief Bounded Lucas order certificates with factor, power and base evidence.
 *
 *  Factors n-1 by trial division, then searches the least base of full multiplicative order
 *  n-1. Budget exhaustion is reported as an explicit inconclusive stop, never as composite.
 *
 *  C++: datamunge/algorithms/lucas_primality.hpp wraps this API (datamunge::algorithms::lucas_primality_*).
 *
 *  Reference: Lehmer (1927), Tests for primality by the converse of Fermat's theorem.
 */
#ifndef DATAMUNGE_ALGORITHMS_LUCAS_PRIMALITY_H
#define DATAMUNGE_ALGORITHMS_LUCAS_PRIMALITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Completion or exhaustion cause (C++ LucasPrimalityStop, same order). */
typedef enum datamunge_algorithms_LucasPrimalityStop {
  DATAMUNGE_ALGORITHMS_LUCAS_SMALL_COMPOSITE = 0,  /**< Input 0 or 1. */
  DATAMUNGE_ALGORITHMS_LUCAS_SMALL_PRIME = 1,      /**< Input 2. */
  DATAMUNGE_ALGORITHMS_LUCAS_EVEN_COMPOSITE = 2,   /**< Even input above 2. */
  DATAMUNGE_ALGORITHMS_LUCAS_FACTOR_BUDGET = 3,    /**< Trial-divisor budget exhausted; inconclusive. */
  DATAMUNGE_ALGORITHMS_LUCAS_BASE_BUDGET = 4,      /**< Base budget exhausted; inconclusive. */
  DATAMUNGE_ALGORITHMS_LUCAS_COMPOSITE_FERMAT = 5, /**< A base violates Fermat's congruence. */
  DATAMUNGE_ALGORITHMS_LUCAS_PRIME_CERTIFICATE = 6 /**< A base has order n-1. */
} datamunge_algorithms_LucasPrimalityStop;

/** @brief Maximum distinct prime factors of a uint64 n-1. */
#define DATAMUNGE_ALGORITHMS_LUCAS_MAX_FACTORS 16

/** @brief One distinct prime factor and its multiplicity. */
typedef struct datamunge_algorithms_LucasPrimePower {
  uint64_t prime;    /**< Prime factor. */
  unsigned exponent; /**< Positive multiplicity. */
} datamunge_algorithms_LucasPrimePower;

/** @brief Work counters. */
typedef struct datamunge_algorithms_LucasPrimalityWork {
  size_t trial_divisors;       /**< Candidate divisor tests. */
  size_t successful_divisions; /**< Exact factor removals. */
  size_t bases;                /**< Examined bases. */
  size_t powers;               /**< Modular exponentiations. */
} datamunge_algorithms_LucasPrimalityWork;

/** @brief Bounded result (C++ LucasPrimalityAnalysis). */
typedef struct datamunge_algorithms_LucasPrimalityAnalysis {
  uint64_t n;                                   /**< Candidate. */
  datamunge_algorithms_LucasPrimalityStop stop; /**< Completion or exhaustion cause. */
  bool conclusive;                              /**< Mathematical prime/composite conclusion. */
  bool prime;                                   /**< Conclusive prime. */
  bool factorization_complete;                  /**< n-1 completely factored. */
  uint64_t remaining;                           /**< Unfactored residual (1 when complete). */
  datamunge_algorithms_LucasPrimePower factors[DATAMUNGE_ALGORITHMS_LUCAS_MAX_FACTORS]; /**< Sorted prime powers. */
  size_t factor_count;                          /**< Number of factors. */
  uint64_t witness;                             /**< Order witness (1 for n = 2), zero when absent. */
  uint64_t composite_base;                      /**< Fermat-failing base, otherwise zero. */
  datamunge_algorithms_LucasPrimalityWork work; /**< Work counters. */
} datamunge_algorithms_LucasPrimalityAnalysis;

/** @brief One trial-divisor test. */
typedef struct datamunge_algorithms_LucasFactorStep {
  uint64_t divisor;      /**< Tested candidate. */
  uint64_t before;       /**< Residual before. */
  uint64_t after;        /**< Residual after all removals. */
  unsigned multiplicity; /**< Removal count. */
} datamunge_algorithms_LucasFactorStep;

/** @brief One modular-power condition. */
typedef struct datamunge_algorithms_LucasPowerCheck {
  uint64_t base;     /**< Tested base. */
  uint64_t factor;   /**< Zero for the Fermat exponent, else a prime q. */
  uint64_t exponent; /**< n-1 or (n-1)/q. */
  uint64_t residue;  /**< base^exponent mod n. */
  bool passed;       /**< Condition outcome. */
} datamunge_algorithms_LucasPowerCheck;

/** @brief One examined base. */
typedef struct datamunge_algorithms_LucasBaseStep {
  uint64_t base;            /**< Examined base. */
  bool fermat_passed;       /**< Full-exponent congruence. */
  uint64_t rejected_factor; /**< First failing q, otherwise zero. */
  bool accepted;            /**< Every order check passed. */
} datamunge_algorithms_LucasBaseStep;

/** @brief Owned history of one run. Release with datamunge_algorithms_LucasPrimalityTrace_free(). */
typedef struct datamunge_algorithms_LucasPrimalityTrace {
  datamunge_algorithms_LucasPrimalityAnalysis analysis; /**< Same-run outcome. */
  datamunge_algorithms_LucasFactorStep* factor_steps;   /**< Trial records. */
  size_t factor_step_count;                             /**< Number of trial records. */
  datamunge_algorithms_LucasPowerCheck* powers;         /**< Power records. */
  size_t power_count;                                   /**< Number of power records. */
  datamunge_algorithms_LucasBaseStep* bases;            /**< Base records. */
  size_t base_count;                                    /**< Number of base records. */
  size_t captured_entries;                              /**< One plus all records. */
} datamunge_algorithms_LucasPrimalityTrace;

/** @brief Decides primality with the default budgets (1000000 trials, 100000 bases).
 *  @return DATAMUNGE_LENGTH_ERROR when the budgets are exhausted. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lucas_primality_test(uint64_t n, bool* out);

/** @brief Bounded analysis; zero budgets permit no trials/bases.
 *  @return DATAMUNGE_LOGIC_ERROR only if the exhaustive base search contradicts the order criterion. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lucas_primality_analyze(
    uint64_t n, size_t max_trial_divisors, size_t max_bases, datamunge_algorithms_LucasPrimalityAnalysis* out);

/** @brief Bounded analysis with records.
 *  @param max_entries Capture cap; zero disables.
 *  @return DATAMUNGE_LENGTH_ERROR "Lucas: trace quota" when the cap is exceeded, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lucas_primality_trace(
    uint64_t n, size_t max_trial_divisors, size_t max_bases, size_t max_entries,
    datamunge_algorithms_LucasPrimalityTrace* out);

/** @brief Releases the record arrays of @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_LucasPrimalityTrace_free(datamunge_algorithms_LucasPrimalityTrace* trace);

/** @brief Default-budget analyses of every n in [first, last] (at most 10000 values).
 *  @p out receives a library-allocated array (release with datamunge_free()).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a reversed or too wide interval, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lucas_primality_census(
    uint64_t first, uint64_t last, datamunge_algorithms_LucasPrimalityAnalysis** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LUCAS_PRIMALITY_H */
