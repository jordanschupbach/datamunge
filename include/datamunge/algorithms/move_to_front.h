/** @file move_to_front.h
 *  @brief Byte move-to-front transform with work counts, per-byte steps and rank summaries.
 *
 *  The alphabet starts as bytes 0..255 in order. Encoding emits each byte's current rank and
 *  moves it to the front; decoding inverts the transform.
 *
 *  C++: datamunge/algorithms/move_to_front.hpp wraps this API (mtf_encode, mtf_decode, the
 *  _analyze and _trace variants, mtf_index_summary, mtf_demo_text).
 *
 *  Reference: Bentley, Sleator, Tarjan and Wei (1986), A locally adaptive data compression
 *  scheme, Commun. ACM 29(4), 320-330.
 */
#ifndef DATAMUNGE_ALGORITHMS_MOVE_TO_FRONT_H
#define DATAMUNGE_ALGORITHMS_MOVE_TO_FRONT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts of one run. */
typedef struct datamunge_algorithms_MTFWork {
  size_t comparisons; /**< Encoder alphabet equality tests (zero when decoding). */
  size_t shifts;      /**< Alphabet entries moved one position right. */
} datamunge_algorithms_MTFWork;

/** @brief One move. */
typedef struct datamunge_algorithms_MTFStep {
  size_t index;               /**< Stream position. */
  unsigned char byte;         /**< Selected byte. */
  int rank;                   /**< Alphabet position before the move. */
  unsigned char front_before; /**< Alphabet front before the move. */
  size_t comparisons;         /**< Encoder equality tests for this byte. */
  size_t shifts;              /**< Right shifts (= rank). */
} datamunge_algorithms_MTFStep;

/** @brief Rank histogram summary. */
typedef struct datamunge_algorithms_MTFIndexSummary {
  size_t histogram[256]; /**< Frequency of each rank. */
  size_t count;          /**< Total ranks. */
  size_t zeros;          /**< Zero ranks. */
  size_t one_to_three;   /**< Ranks 1..3. */
  size_t four_or_more;   /**< Ranks 4..255. */
  double mean;           /**< Mean rank (0 if empty). */
  double median;         /**< Median rank (0 if empty). */
  double entropy_bits;   /**< Empirical entropy in bits (0 if empty). */
} datamunge_algorithms_MTFIndexSummary;

/** @brief Encodes @p n bytes.
 *  @param data Bytes.  @param n Count.
 *  @param indices Buffer of n ranks.
 *  @param work Receives the work counts (may be NULL).
 *  @param steps Buffer of n steps (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("MTF: work count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mtf_encode(const char* data, size_t n, int* indices,
                                                                 datamunge_algorithms_MTFWork* work,
                                                                 datamunge_algorithms_MTFStep* steps);

/** @brief Decodes @p n ranks.
 *  @param indices Ranks in 0..255.  @param n Count.
 *  @param bytes Buffer of n bytes.
 *  @param work Receives the work counts (may be NULL).
 *  @param steps Buffer of n steps (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MTF: rank must lie in0..255"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mtf_decode(const int* indices, size_t n, char* bytes,
                                                                 datamunge_algorithms_MTFWork* work,
                                                                 datamunge_algorithms_MTFStep* steps);

/** @brief Validates ranks.
 *  @param indices Ranks.  @param n Count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MTF: rank must lie in0..255"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mtf_validate(const int* indices, size_t n);

/** @brief Capture units (3n) of a trace of length @p n.
 *  @param n Stream length.  @param max_entries Quota; zero disables it.
 *  @param out Receives 3n.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("MTF: capture geometry overflow", "MTF: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mtf_trace_quota(size_t n, size_t max_entries, size_t* out);

/** @brief Histogram, mean, median and entropy of ranks.
 *  @param indices Ranks.  @param n Count.  @param out Receives the summary.
 *  @return As datamunge_algorithms_mtf_validate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mtf_index_summary(const int* indices, size_t n,
                                                                        datamunge_algorithms_MTFIndexSummary* out);

/** @brief A repetitive demonstration sentence.
 *  @return Static NUL-terminated text. */
DATAMUNGE_C_API const char* datamunge_algorithms_mtf_demo_text(void);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MOVE_TO_FRONT_H */
