/** @file factorial_design.h
 *  @brief Two-level full and regular fractional factorial designs with defining relations and
 *         alias sets (factor letters A..Z without I, as in R's FrF2).
 *
 *  C++: datamunge/stats/factorial_design.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_FACTORIAL_DESIGN_H
#define DATAMUNGE_STATS_FACTORIAL_DESIGN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A two-level design in standard order with its aliasing structure. All arrays and strings
 *  are library-allocated; release them with datamunge_stats_TwoLevelDesign_clear(). */
typedef struct datamunge_stats_TwoLevelDesign {
  double* runs;                 /**< run_count x factor_count levels -1/+1 (row-major). */
  size_t run_count;             /**< Number of runs 2^(k - q). */
  size_t factor_count;          /**< Number of factors k. */
  char** factors;               /**< factor_count single-letter names. */
  char** generators;            /**< generator_count words such as "E=ABC". */
  size_t generator_count;       /**< Number of generated factors q. */
  char** defining_relation;     /**< 2^q - 1 words, sorted by length then alphabetically. */
  size_t defining_relation_count; /**< Number of words in the defining relation. */
  size_t* word_length_pattern;  /**< Counts of words of length 3, 4, ..., k (k - 2 entries; none for k < 3). */
  size_t word_length_pattern_size; /**< Entries of word_length_pattern. */
  size_t resolution;            /**< Shortest word length; 0 for a full factorial. */
} datamunge_stats_TwoLevelDesign;

/** @brief Releases the arrays and strings of @p design and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_TwoLevelDesign_clear(datamunge_stats_TwoLevelDesign* design);

/** @brief Full 2^k factorial design in standard order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("full_factorial_design: need 1 to 20 factors")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_full_factorial_design(size_t factors,
                                                                      datamunge_stats_TwoLevelDesign* out);

/** @brief Regular 2^(k-q) fractional factorial design from @p q generator words over the base
 *         factors (e.g. "ABC" defines the first generated factor as A*B*C).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("fractional_factorial_design: need 2 to 20
 *          factors", "...: need between 1 and k-1 generators", "...: generator letters must name
 *          base factors", "...: repeated letter in a generator", "...: generator words need at least
 *          two letters", "...: generator words must be distinct") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fractional_factorial_design(size_t factors,
                                                                            const datamunge_text* generators,
                                                                            size_t q,
                                                                            datamunge_stats_TwoLevelDesign* out);

/** @brief Alias sets: groups of words; group g is words[offsets[g]] .. words[offsets[g + 1] - 1].
 *  Release with datamunge_stats_AliasSets_clear(). */
typedef struct datamunge_stats_AliasSets {
  char** words;          /**< All member words, group by group. */
  size_t word_count;     /**< Number of words. */
  size_t* offsets;       /**< group_count + 1 offsets into words. */
  size_t group_count;    /**< Number of alias sets. */
} datamunge_stats_AliasSets;

/** @brief Releases the arrays and strings of @p sets and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_AliasSets_clear(datamunge_stats_AliasSets* sets);

/** @brief Sets of effects of order at most @p max_order that share a column of a design with
 *         @p factor_count factors and the given defining relation words. Each set is sorted by
 *         length then alphabetically, and the sets by their first word; effects aliased with the
 *         mean and unaliased effects are omitted.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("alias_sets: max_order must be between 1 and
 *          the number of factors"; "alias_sets: at most 25 factors" and "alias_sets: unknown factor
 *          letter in the defining relation", cases that were undefined in the C++ original) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_alias_sets(size_t factor_count, const datamunge_text* defining_relation,
                                                           size_t word_count, size_t max_order,
                                                           datamunge_stats_AliasSets* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FACTORIAL_DESIGN_H */
