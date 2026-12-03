/** @file dice_coefficient.h
 *  @brief Byte-bigram multiset Dice and Jaccard overlap, with the actual occurrence consumption.
 *
 *  C++: datamunge/algorithms/dice_coefficient.hpp wraps this API (datamunge::algorithms::
 *  dice_overlap_counts, dice_coefficient, dice_coefficient_trace).
 *
 *  Reference: L. R. Dice (1945), Measures of the Amount of Ecologic Association Between Species,
 *  Ecology 26(3), 297-302 (normalization extended here to multiset counts).
 */
#ifndef DATAMUNGE_ALGORITHMS_DICE_COEFFICIENT_H
#define DATAMUNGE_ALGORITHMS_DICE_COEFFICIENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Multiset sizes, intersection and scores. */
typedef struct datamunge_algorithms_DiceOverlap {
  size_t left_bigrams;  /**< Left occurrences. */
  size_t right_bigrams; /**< Right occurrences. */
  size_t shared;        /**< Multiset intersection. */
  size_t total;         /**< left + right. */
  size_t union_count;   /**< total - shared. */
  double coefficient;   /**< 2*shared/total (empty convention when total = 0). */
  double jaccard;       /**< shared/union (empty convention when union = 0). */
} datamunge_algorithms_DiceOverlap;

/** @brief Per-key counts. */
typedef struct datamunge_algorithms_DiceBigramCount {
  uint16_t key;        /**< First byte high, second byte low. */
  size_t left_count;   /**< Left occurrences. */
  size_t right_count;  /**< Right occurrences. */
  size_t shared_count; /**< Consumed left occurrences. */
} datamunge_algorithms_DiceBigramCount;

/** @brief One right-occurrence lookup. */
typedef struct datamunge_algorithms_DiceConsumeEvent {
  size_t right_offset;     /**< Offset in the right string. */
  uint16_t key;            /**< Bigram key. */
  size_t remaining_before; /**< Unconsumed left multiplicity before. */
  size_t remaining_after;  /**< After. */
  bool matched;            /**< Whether one left occurrence was consumed. */
} datamunge_algorithms_DiceConsumeEvent;

/** @brief Kernel work. */
typedef struct datamunge_algorithms_DiceWork {
  size_t left_updates;  /**< Left occurrence updates. */
  size_t right_lookups; /**< Right lookups. */
  size_t matches;       /**< Consumptions. */
  size_t misses;        /**< Missed lookups. */
} datamunge_algorithms_DiceWork;

/** @brief Complete trace. Release with datamunge_algorithms_DiceTrace_free(). */
typedef struct datamunge_algorithms_DiceTrace {
  datamunge_text left;                            /**< Copy of the left bytes. */
  datamunge_text right;                           /**< Copy of the right bytes. */
  datamunge_algorithms_DiceOverlap overlap;       /**< Totals and scores. */
  datamunge_algorithms_DiceBigramCount* counts;   /**< Distinct keys, ascending. */
  size_t count_size;                              /**< Number of keys. */
  datamunge_algorithms_DiceConsumeEvent* events;  /**< Lookups in right-offset order. */
  size_t event_count;                             /**< Number of events. */
  datamunge_algorithms_DiceWork work;             /**< Work. */
} datamunge_algorithms_DiceTrace;

/** @brief Overlap scores from counts.
 *  @param left Left occurrences.
 *  @param right Right occurrences.
 *  @param shared Intersection (at most min(left,right)).
 *  @param empty_equal Score used when a denominator is zero.
 *  @param out Receives the overlap.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("dice_overlap_counts: intersection exceeds a side");
 *          DATAMUNGE_LENGTH_ERROR ("dice_overlap_counts: complete sum overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dice_overlap_counts(size_t left, size_t right, size_t shared,
                                                                          bool empty_equal,
                                                                          datamunge_algorithms_DiceOverlap* out);

/** @brief Byte-bigram Dice coefficient (1 for equal strings, 0 when either has under two bytes).
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param out Receives the coefficient.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dice_coefficient(datamunge_text a, datamunge_text b, double* out);

/** @brief Counts, consumption events and scores.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param max_bigrams Cap on total occurrences; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("dice_coefficient_trace: complete occurrence cap or event
 *          capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dice_coefficient_trace(datamunge_text a, datamunge_text b,
                                                                             size_t max_bigrams,
                                                                             datamunge_algorithms_DiceTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DiceTrace_free(datamunge_algorithms_DiceTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DICE_COEFFICIENT_H */
