/** @file lis.h
 *  @brief Strict longest increasing subsequence by minimal tails (patience/lower-bound) with
 *         optional capture of every comparison, frontier update and predecessor link.
 *
 *  C++: datamunge/algorithms/lis.hpp wraps this API (datamunge::algorithms::longest_increasing_subsequence,
 *  lis_analyze, lis_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_LIS_H
#define DATAMUNGE_ALGORITHMS_LIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Selected search/update/backtrack operation counts (C++: LISWork). */
typedef struct datamunge_algorithms_LISWork {
  size_t comparisons;  /**< Frontier-value < incoming-value comparisons. */
  size_t appends;      /**< New length classes appended. */
  size_t replacements; /**< Existing tail classes overwritten. */
  size_t backtrack;    /**< Indices visited while reconstructing the witness. */
} datamunge_algorithms_LISWork;

/** @brief Optimal witness and work. Release with datamunge_algorithms_LISAnalysis_free(). */
typedef struct datamunge_algorithms_LISAnalysis {
  int* sequence;                     /**< Selected values in input order (library-allocated). */
  size_t* indices;                   /**< Original indices of sequence (library-allocated). */
  size_t length;                     /**< Length of sequence and indices. */
  datamunge_algorithms_LISWork work; /**< Operation counts. */
} datamunge_algorithms_LISAnalysis;

/** @brief One lower-bound probe (C++: LISProbe). */
typedef struct datamunge_algorithms_LISProbe {
  size_t input_index; /**< Element being inserted. */
  size_t low;         /**< Inclusive bound before the probe. */
  size_t high;        /**< Exclusive bound before the probe. */
  size_t middle;      /**< Frontier class tested. */
  size_t tail_index;  /**< Original index stored in that class. */
  int tail_value;     /**< Value at tail_index. */
  bool less;          /**< tail_value < input[input_index]. */
} datamunge_algorithms_LISProbe;

/** @brief Frontier snapshots around one insertion (C++: LISInsertion). */
typedef struct datamunge_algorithms_LISInsertion {
  size_t input_index;  /**< Element inserted. */
  size_t length_class; /**< Class replaced or appended. */
  size_t predecessor;  /**< Witness predecessor, or SIZE_MAX. */
  size_t* before;      /**< Tail indices before the update (library-allocated). */
  size_t before_count; /**< Length of before. */
  size_t* after;       /**< Tail indices after the update (library-allocated). */
  size_t after_count;  /**< Length of after. */
} datamunge_algorithms_LISInsertion;

/** @brief Complete execution record. Release with datamunge_algorithms_LISTrace_free(). */
typedef struct datamunge_algorithms_LISTrace {
  int* input;                                   /**< Copy of the input. */
  size_t input_count;                           /**< Input length (also the predecessor length). */
  size_t* predecessor;                          /**< Predecessor links, SIZE_MAX when absent. */
  size_t* final_tails;                          /**< Final minimal-tail indices. */
  size_t final_tail_count;                      /**< Length of final_tails. */
  datamunge_algorithms_LISProbe* probes;        /**< Chronological probes. */
  size_t probe_count;                           /**< Number of probes. */
  datamunge_algorithms_LISInsertion* insertions; /**< One per input element. */
  size_t insertion_count;                       /**< Number of insertions. */
  datamunge_algorithms_LISAnalysis analysis;    /**< Witness and work. */
  size_t captured_entries;                      /**< Logical capture count. */
} datamunge_algorithms_LISTrace;

/** @brief Analyzes the strict LIS of @p input.
 *  @param input Values.
 *  @param n Number of values.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("LIS complete vector/work geometry", "LIS count
 *          overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lis_analyze(const int* input, size_t n,
                                                                  datamunge_algorithms_LISAnalysis* out);

/** @brief The same run with complete capture.
 *  @param input Values.
 *  @param n Number of values.
 *  @param max_entries Logical capture quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("LIS actual capture quota", "LIS input capture
 *          geometry", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lis_trace(const int* input, size_t n, size_t max_entries,
                                                                datamunge_algorithms_LISTrace* out);

/** @brief Releases an analysis' members and zeroes it (NULL ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LISAnalysis_free(datamunge_algorithms_LISAnalysis* analysis);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LISTrace_free(datamunge_algorithms_LISTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LIS_H */
