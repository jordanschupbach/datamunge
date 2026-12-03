/** @file hirschberg.h
 *  @brief Linear-space Hirschberg global alignment with work counters and optional split
 *         traces.
 *
 *  Bytes are compared exactly (including NUL); '-' is reserved for inserted gaps. The first
 *  string is split at its midpoint, forward and reverse rolling Needleman-Wunsch rows choose
 *  the first maximizing crossing column, and one-character subproblems use Needleman-Wunsch
 *  tie rules (diagonal, then up, then left). With orient_shorter the shorter string is used as
 *  the row dimension and the result is transposed back.
 *
 *  C++: datamunge/algorithms/hirschberg.hpp wraps this API.
 *
 *  Reference: D. S. Hirschberg (1975), A linear space algorithm for computing maximal common
 *  subsequences, Communications of the ACM 18(6), 341-343.
 */
#ifndef DATAMUNGE_ALGORITHMS_HIRSCHBERG_H
#define DATAMUNGE_ALGORITHMS_HIRSCHBERG_H

#include <datamunge/algorithms/alignment_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Orientation and caps (zero disables a cap); the C++ defaults are true, 1e6, 1e7,
 *         1e6. */
typedef struct datamunge_algorithms_HirschbergOptions {
  bool orient_shorter;      /**< Transpose so the row dimension is the shorter string. */
  size_t max_input_bytes;   /**< Cap on |a| + |b|. */
  size_t max_work_cells;    /**< Cap on rolling cells plus base pair scans. */
  size_t max_trace_entries; /**< Cap on captured split entries. */
} datamunge_algorithms_HirschbergOptions;

/** @brief Actual work counts. */
typedef struct datamunge_algorithms_HirschbergWork {
  size_t calls;             /**< Recursive invocations, including empty/base cases. */
  size_t rolling_cells;     /**< Scored cells in forward/reverse rolling sweeps. */
  size_t base_pairs;        /**< Character-pair scans in one-character base cases. */
  size_t profile_positions; /**< Candidate split columns tested. */
  size_t peak_score_slots;  /**< Peak live score-row elements. */
  size_t max_depth;         /**< Recursive depth, root 1. */
} datamunge_algorithms_HirschbergWork;

/** @brief Library-owned alignment, work and orientation. Release with
 *         datamunge_algorithms_HirschbergRun_free(). */
typedef struct datamunge_algorithms_HirschbergRun {
  datamunge_algorithms_Alignment alignment; /**< Optimal global alignment in caller order. */
  datamunge_algorithms_HirschbergWork work; /**< Work counts. */
  bool transposed;                          /**< Internal first string was the caller's second. */
} datamunge_algorithms_HirschbergRun;

/** @brief One non-base split. Its score rows live in the owning trace's values pool: forward
 *         at [values_offset, +width), reverse next, total next. */
typedef struct datamunge_algorithms_HirschbergSplit {
  size_t a_begin;       /**< First-input subrange start (internal orientation). */
  size_t a_end;         /**< First-input subrange end (exclusive). */
  size_t b_begin;       /**< Second-input subrange start. */
  size_t b_end;         /**< Second-input subrange end (exclusive). */
  size_t depth;         /**< Call depth, root 1. */
  size_t a_mid;         /**< Global midpoint of the first-input range. */
  size_t b_mid;         /**< First maximizing global crossing column. */
  size_t values_offset; /**< Start of this split's rows in the values pool. */
  size_t width;         /**< Row length: subrange_b + 1. */
} datamunge_algorithms_HirschbergSplit;

/** @brief Library-owned run plus split records. Release with
 *         datamunge_algorithms_HirschbergTrace_free(). */
typedef struct datamunge_algorithms_HirschbergTrace {
  datamunge_algorithms_HirschbergRun run;      /**< Result, work and orientation. */
  datamunge_algorithms_HirschbergSplit* splits; /**< Non-base splits in call order. */
  size_t split_count;                          /**< Number of splits. */
  int* values;                                 /**< Pooled forward/reverse/total rows. */
  size_t values_size;                          /**< Number of pooled values. */
  size_t captured_entries;                     /**< One plus 3 * width per split. */
} datamunge_algorithms_HirschbergTrace;

/** @brief Releases a run's strings and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_HirschbergRun_free(datamunge_algorithms_HirschbergRun* r);
/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HirschbergTrace_free(datamunge_algorithms_HirschbergTrace* t);

/** @brief Optimal global alignment without orientation change or caps.
 *  @param a First string bytes.
 *  @param a_size Its length.
 *  @param b Second string bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param out Receives the alignment (NUL-terminated rows).
 *  @return As datamunge_algorithms_hirschberg_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hirschberg(const char* a, size_t a_size, const char* b,
                                                                 size_t b_size,
                                                                 datamunge_algorithms_AlignmentScoring scoring,
                                                                 datamunge_algorithms_Alignment* out);

/** @brief Optimal global alignment with orientation, caps and work counters.
 *  @param a First string bytes.
 *  @param a_size Its length.
 *  @param b Second string bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param options Orientation and caps.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Hirschberg input '-' reserved for
 *          inserted gaps"); DATAMUNGE_LENGTH_ERROR ("Hirschberg input/output length limit",
 *          "Hirschberg complete input limit", "Hirschberg online work limit", "Hirschberg
 *          count overflow", "Hirschberg count product overflow"); DATAMUNGE_OVERFLOW
 *          ("Hirschberg conservative int score domain"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hirschberg_run(const char* a, size_t a_size, const char* b,
                                                                     size_t b_size,
                                                                     datamunge_algorithms_AlignmentScoring scoring,
                                                                     datamunge_algorithms_HirschbergOptions options,
                                                                     datamunge_algorithms_HirschbergRun* out);

/** @brief The run with every split's score rows recorded.
 *  @param a First string bytes.
 *  @param a_size Its length.
 *  @param b Second string bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param options Orientation and caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_hirschberg_run(), plus DATAMUNGE_LENGTH_ERROR ("Hirschberg
 *          online split limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hirschberg_trace(const char* a, size_t a_size, const char* b,
                                                                       size_t b_size,
                                                                       datamunge_algorithms_AlignmentScoring scoring,
                                                                       datamunge_algorithms_HirschbergOptions options,
                                                                       datamunge_algorithms_HirschbergTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HIRSCHBERG_H */
