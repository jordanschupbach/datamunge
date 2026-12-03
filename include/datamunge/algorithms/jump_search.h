/** @file jump_search.h
 *  @brief Checked integer block-search schedules and actual read/branch histories.
 *
 *  Jump search reads block ends (block size floor(sqrt(n))) until one is >= key, then scans
 *  that block from its beginning for the first equal value.
 *
 *  C++: datamunge/algorithms/jump_search.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_JUMP_SEARCH_H
#define DATAMUNGE_ALGORITHMS_JUMP_SEARCH_H

#include <datamunge/algorithms/search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Exact block schedule for a sorted-array length (all zero for an empty array). */
typedef struct datamunge_algorithms_JumpSearchSchedule {
  size_t length;      /**< Admitted length fitting ptrdiff_t. */
  size_t block_size;  /**< Exact floor square root, or zero for empty input. */
  size_t block_count; /**< ceil(length / block_size), zero for empty input. */
  size_t max_probes;  /**< Conservative combined block and scan read bound. */
} datamunge_algorithms_JumpSearchSchedule;

/** @brief Logical comparisons/reads performed. */
typedef struct datamunge_algorithms_JumpSearchWork {
  size_t block_reads;   /**< Block-end probes and >= tests. */
  size_t scan_reads;    /**< Linear-scan probes and == tests. */
  size_t greater_tests; /**< > key tests after failed scan equality. */
} datamunge_algorithms_JumpSearchWork;

/** @brief Search answer, schedule and work of one execution. */
typedef struct datamunge_algorithms_JumpSearchAnalysis {
  datamunge_algorithms_SearchResult result;       /**< First-match answer. */
  datamunge_algorithms_JumpSearchSchedule schedule; /**< Schedule prepared before reading. */
  datamunge_algorithms_JumpSearchWork work;       /**< Logical work. */
} datamunge_algorithms_JumpSearchAnalysis;

/** @brief Branch taken after one read. */
typedef enum datamunge_algorithms_JumpSearchAction {
  DATAMUNGE_ALGORITHMS_JUMP_SEARCH_ADVANCE = 0,  /**< Block end below key; advance. */
  DATAMUNGE_ALGORITHMS_JUMP_SEARCH_SELECT = 1,   /**< Block end >= key; scan this block. */
  DATAMUNGE_ALGORITHMS_JUMP_SEARCH_CONTINUE = 2, /**< Scan value below key; continue. */
  DATAMUNGE_ALGORITHMS_JUMP_SEARCH_FOUND = 3,    /**< Scan value equals key. */
  DATAMUNGE_ALGORITHMS_JUMP_SEARCH_PASSED = 4    /**< Scan value above key; absent. */
} datamunge_algorithms_JumpSearchAction;

/** @brief One inspected value, its active block and the resulting branch. */
typedef struct datamunge_algorithms_JumpSearchProbe {
  size_t block_begin;                          /**< Active block's inclusive lower bound. */
  size_t block_end;                            /**< Active block's exclusive upper bound. */
  size_t index;                                /**< Inspected array index. */
  int value;                                   /**< Read value. */
  datamunge_algorithms_JumpSearchAction action; /**< Selected branch. */
} datamunge_algorithms_JumpSearchProbe;

/** @brief Analysis and chronological reads. Release with datamunge_algorithms_JumpSearchTrace_free(). */
typedef struct datamunge_algorithms_JumpSearchTrace {
  datamunge_algorithms_JumpSearchAnalysis analysis; /**< Result, schedule and work. */
  datamunge_algorithms_JumpSearchProbe* probes;     /**< Library-allocated records (NULL when none). */
  size_t probe_count;                               /**< Number of records. */
} datamunge_algorithms_JumpSearchTrace;

/** @brief Releases @p trace's records and zeroes it (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_JumpSearchTrace_free(datamunge_algorithms_JumpSearchTrace* trace);

/** @brief Prepares the floor-square-root block schedule for @p length.
 *  @param length Array length, zero allowed.
 *  @param out Receives the schedule.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR when the length or bound is not representable. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jump_search_schedule(
    size_t length, datamunge_algorithms_JumpSearchSchedule* out);

/** @brief Finds the first element equal to @p key in nondecreasing @p a (unchecked).
 *  @param a The array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @param out Receives the analysis (result.index -1 when absent).
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR on representability limits. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jump_search_analyze(
    const int* a, size_t n, int key, datamunge_algorithms_JumpSearchAnalysis* out);

/** @brief As datamunge_algorithms_jump_search_analyze(), recording every read.
 *  @param a The array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @param max_entries Record ceiling, admitted before each read; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_JumpSearchTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR over the ceiling or on representability limits;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jump_search_trace(
    const int* a, size_t n, int key, size_t max_entries, datamunge_algorithms_JumpSearchTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_JUMP_SEARCH_H */
