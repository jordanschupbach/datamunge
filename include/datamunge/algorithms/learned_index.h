/** @file learned_index.h
 *  @brief Piecewise linear rank prediction with certified integer search bounds.
 *
 *  One least-squares rank predictor per fixed-width key interval, with the extremal integer
 *  residuals of every query in the interval, so a lower-bound search only scans the certified
 *  rank window.
 *
 *  C++: datamunge/algorithms/learned_index.hpp wraps this API (datamunge::algorithms::LearnedIndex).
 *
 *  Reference: T. Kraska, A. Beutel, E. H. Chi, J. Dean and N. Polyzotis (2018), The case for
 *  learned index structures, SIGMOD, 489-504.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEARNED_INDEX_H
#define DATAMUNGE_ALGORITHMS_LEARNED_INDEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fitted rank coefficients and extremal signed residuals of one interval. */
typedef struct datamunge_algorithms_LearnedIndexSegment {
  double intercept;  /**< Rank at the interval origin before flooring. */
  double slope;      /**< Rank change over one full interval. */
  int64_t min_error; /**< Lower bound on true rank minus predicted rank (at most 0). */
  int64_t max_error; /**< Upper bound on true rank minus predicted rank (at least 0). */
} datamunge_algorithms_LearnedIndexSegment;

/** @brief An index: sorted keys, interval width and one segment per interval.
 *
 *  datamunge_algorithms_LearnedIndex_create() returns an owning instance (release with
 *  datamunge_algorithms_LearnedIndex_free()); a caller may also fill one with borrowed pointers
 *  (keys plus segments from datamunge_algorithms_learned_index_fit()) and must then not free it. */
typedef struct datamunge_algorithms_LearnedIndex {
  const int32_t* keys;                                /**< Nonempty sorted keys. */
  size_t size;                                        /**< Number of keys. */
  int64_t width;                                      /**< Positive interval width. */
  const datamunge_algorithms_LearnedIndexSegment* segments; /**< Interval models in key order. */
  size_t segment_count;                               /**< Number of intervals. */
} datamunge_algorithms_LearnedIndex;

/** @brief Fits the interval models of sorted @p keys.
 *  @param keys Nonempty sorted keys (duplicates allowed).
 *  @param n Number of keys.
 *  @param width Positive interval width in key units (intervals start at the first key).
 *  @param segments Receives the models (release with datamunge_free()).
 *  @param count Receives the number of models.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LearnedIndex requires sorted keys and positive width");
 *          DATAMUNGE_LENGTH_ERROR ("LearnedIndex rank exceeds supported range", "LearnedIndex interval count
 *          exceeds one million"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_learned_index_fit(const int32_t* keys, size_t n, int64_t width,
                                                                        datamunge_algorithms_LearnedIndexSegment** segments,
                                                                        size_t* count);

/** @brief Builds an owning index (copies @p keys).
 *  @param keys Nonempty sorted keys.
 *  @param n Number of keys.
 *  @param width Positive interval width.
 *  @param out Receives the index (zeroed on failure).
 *  @return As datamunge_algorithms_learned_index_fit(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_LearnedIndex_create(const int32_t* keys, size_t n, int64_t width,
                                                                          datamunge_algorithms_LearnedIndex* out);

/** @brief Releases an index from datamunge_algorithms_LearnedIndex_create() and zeroes it (NULL is ignored).
 *  @param index The index. */
DATAMUNGE_C_API void datamunge_algorithms_LearnedIndex_free(datamunge_algorithms_LearnedIndex* index);

/** @brief Integer rank prediction floor(intercept + slope * offset / width), clamped to [0, size].
 *  @param index The index.
 *  @param segment The interval model.
 *  @param offset Nonnegative offset from the interval start.
 *  @return The predicted rank. */
DATAMUNGE_C_API int64_t datamunge_algorithms_learned_index_estimate(const datamunge_algorithms_LearnedIndex* index,
                                                                    const datamunge_algorithms_LearnedIndexSegment* segment,
                                                                    int64_t offset);

/** @brief Inclusive rank window [lo, hi] containing the insertion rank of @p key.
 *  @param index The index.
 *  @param key Query key.
 *  @param lo Receives the lower bound.
 *  @param hi Receives the upper bound. */
DATAMUNGE_C_API void datamunge_algorithms_learned_index_rank_bounds(const datamunge_algorithms_LearnedIndex* index,
                                                                    int32_t key, size_t* lo, size_t* hi);

/** @brief First rank whose key is >= @p key (binary search inside the certified window).
 *  @param index The index.
 *  @param key Query key.
 *  @return Insertion rank in [0, size]. */
DATAMUNGE_C_API size_t datamunge_algorithms_learned_index_lower_bound(const datamunge_algorithms_LearnedIndex* index,
                                                                      int32_t key);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEARNED_INDEX_H */
