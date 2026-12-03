/** @file fisher_yates.h
 *  @brief Seeded Fisher-Yates shuffles with work counters, stage traces, explicit choices and
 *         complete bounded censuses of shuffle models.
 *
 *  The seeded shuffle draws j = uniform_u64(0, i) for i = n-1 down to 1 from a SplitMix64
 *  stream (Lemire rejection, random.h) and swaps positions i and j of a copy of the input.
 *  Raw words, including rejections, are counted.
 *
 *  C++: datamunge/algorithms/fisher_yates.hpp wraps this API.
 *
 *  Reference: R. Durstenfeld (1964), Algorithm 235: Random permutation, Communications of the
 *  ACM 7(7), 420.
 */
#ifndef DATAMUNGE_ALGORITHMS_FISHER_YATES_H
#define DATAMUNGE_ALGORITHMS_FISHER_YATES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Library-owned permuted values and counters. Release with
 *         datamunge_algorithms_ShuffleOutcome_free(). */
typedef struct datamunge_algorithms_ShuffleOutcome {
  int* values;             /**< Permuted values (NULL when empty). */
  size_t size;             /**< Number of values. */
  size_t stages;           /**< Swap attempts, including i == j. */
  size_t nontrivial_swaps; /**< Attempts with i != j. */
  uint64_t random_words;   /**< Raw words consumed, including rejections. */
} datamunge_algorithms_ShuffleOutcome;

/** @brief One stage of a seeded shuffle. */
typedef struct datamunge_algorithms_ShuffleStep {
  size_t i;              /**< Position finalized now. */
  size_t j;              /**< Accepted draw in [0, i]. */
  int at_i;              /**< Value at i before the swap. */
  int at_j;              /**< Value at j before the swap. */
  uint64_t random_words; /**< Raw words consumed by this stage. */
} datamunge_algorithms_ShuffleStep;

/** @brief Library-owned input copy, outcome and stages. Release with
 *         datamunge_algorithms_ShuffleTrace_free(). */
typedef struct datamunge_algorithms_ShuffleTrace {
  int* input;                                  /**< Original values. */
  size_t input_size;                           /**< Number of values. */
  datamunge_algorithms_ShuffleOutcome outcome; /**< Final values and counters. */
  datamunge_algorithms_ShuffleStep* steps;     /**< Stages in descending i order. */
  size_t step_count;                           /**< Number of stages. */
} datamunge_algorithms_ShuffleTrace;

/** @brief Shuffle model enumerated by datamunge_algorithms_shuffle_choice_census(). */
typedef enum datamunge_algorithms_ShuffleCensusRule {
  DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_FISHER_YATES = 0,  /**< n! shrinking-range choices. */
  DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_ALL_POSITIONS = 1, /**< n^n full-range choices. */
  DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_CYCLIC_SHIFT = 2   /**< max(n, 1) rotations. */
} datamunge_algorithms_ShuffleCensusRule;

/** @brief Library-owned census of labelled outputs. Release with
 *         datamunge_algorithms_ShuffleCensus_free(). */
typedef struct datamunge_algorithms_ShuffleCensus {
  uint64_t outcomes;            /**< Executions counted. */
  size_t work_units;            /**< Checked n*n + outcomes*(n+1) budget units. */
  size_t n;                     /**< Number of labels. */
  uint64_t* by_position;        /**< n-by-n row-major counts: [position][label]. */
  int* permutations;            /**< Distinct observed permutations, lexicographically ascending,
                                     n labels each. */
  uint64_t* permutation_counts; /**< Multiplicity of each distinct permutation. */
  size_t permutation_count;     /**< Number of distinct permutations. */
} datamunge_algorithms_ShuffleCensus;

/** @brief Releases an outcome's values and zeroes it (NULL is accepted).
 *  @param o The outcome. */
DATAMUNGE_C_API void datamunge_algorithms_ShuffleOutcome_free(datamunge_algorithms_ShuffleOutcome* o);
/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ShuffleTrace_free(datamunge_algorithms_ShuffleTrace* t);
/** @brief Releases a census's arrays and zeroes it (NULL is accepted).
 *  @param c The census. */
DATAMUNGE_C_API void datamunge_algorithms_ShuffleCensus_free(datamunge_algorithms_ShuffleCensus* c);

/** @brief Seeded Fisher-Yates shuffle of a copy of @p items with counters.
 *  @param items Values (may be NULL when n is 0).
 *  @param n Number of values.
 *  @param seed SplitMix64 seed.
 *  @param out Receives the outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("shuffle raw-word count overflow", "shuffle word
 *          count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fisher_yates_shuffle_work(const int* items, size_t n,
                                                                               uint64_t seed,
                                                                               datamunge_algorithms_ShuffleOutcome* out);

/** @brief The seeded shuffle with every stage recorded.
 *  @param items Values.
 *  @param n Number of values.
 *  @param seed SplitMix64 seed.
 *  @param max_entries Cap on 2n + stages (zero disables).
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_fisher_yates_shuffle_work(), plus DATAMUNGE_LENGTH_ERROR
 *          ("complete shuffle budget exceeded", "shuffle stage capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fisher_yates_shuffle_trace(
    const int* items, size_t n, uint64_t seed, size_t max_entries, datamunge_algorithms_ShuffleTrace* out);

/** @brief Applies explicit accepted indices (choices[k] in [0, n-k-1], for i = n-1-k).
 *  @param items Values.
 *  @param n Number of values.
 *  @param choices n-1 indices (none when n <= 1).
 *  @param choice_count Number of choices.
 *  @param out Caller buffer of n values receiving the permutation.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("shuffle choice count", "shuffle choice
 *          outside prefix"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fisher_yates_from_choices(const int* items, size_t n,
                                                                               const size_t* choices,
                                                                               size_t choice_count, int* out);

/** @brief Census of seeded shuffles of the labels 0..n-1 for seeds first_seed .. first_seed +
 *         trials - 1.
 *  @param n Number of labels.
 *  @param first_seed First seed.
 *  @param trials Number of seeds.
 *  @param max_work Cap on n*n + trials*(n+1) (zero disables).
 *  @param out Receives the census.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("shuffle seed interval wraps");
 *          DATAMUNGE_LENGTH_ERROR ("shuffle census label capacity", "complete shuffle budget
 *          exceeded"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fisher_yates_seed_census(size_t n, uint64_t first_seed,
                                                                              uint64_t trials, size_t max_work,
                                                                              datamunge_algorithms_ShuffleCensus* out);

/** @brief Census of every choice sequence of a shuffle model on the labels 0..n-1.
 *  @param n Number of labels.
 *  @param rule A datamunge_algorithms_ShuffleCensusRule value.
 *  @param max_work Cap on n*n + outcomes*(n+1) (zero disables).
 *  @param out Receives the census.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("unknown shuffle census rule");
 *          DATAMUNGE_LENGTH_ERROR ("shuffle census label capacity", "shuffle choice count
 *          overflow", "complete shuffle budget exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shuffle_choice_census(size_t n, int rule, size_t max_work,
                                                                           datamunge_algorithms_ShuffleCensus* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FISHER_YATES_H */
