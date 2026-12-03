/** @file merge.h
 *  @brief Stable two-run merge and a K-way tuple-heap merge of sorted int runs (ordinary or
 *         deduplicating), with operation counts and optional capture of every heap push/pop.
 *
 *  C++: datamunge/algorithms/merge.hpp wraps this API (datamunge::algorithms::simple_merge,
 *  k_way_merge, union_merge, k_way_merge_analyze, k_way_merge_trace). The heap orders
 *  (value, list, index) tuples, so the output order is unique; node_comparisons counts this
 *  library's binary-heap comparisons.
 */
#ifndef DATAMUNGE_ALGORITHMS_MERGE_H
#define DATAMUNGE_ALGORITHMS_MERGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A sorted run (borrowed input, or library-allocated inside a trace). */
typedef struct datamunge_algorithms_MergeRun {
  const int* data; /**< Values in nondecreasing order. */
  size_t size;     /**< Number of values. */
} datamunge_algorithms_MergeRun;

/** @brief Heap operation kind (C++: MergeHeapKind). */
typedef enum datamunge_algorithms_MergeHeapKind {
  DATAMUNGE_ALGORITHMS_MERGE_PUSH = 0, /**< Front insertion. */
  DATAMUNGE_ALGORITHMS_MERGE_POP = 1   /**< Minimum removal. */
} datamunge_algorithms_MergeHeapKind;

/** @brief One heap operation (C++: MergeHeapStep). */
typedef struct datamunge_algorithms_MergeHeapStep {
  int kind;           /**< datamunge_algorithms_MergeHeapKind. */
  int value;          /**< Value. */
  size_t list;        /**< Run index. */
  size_t index;       /**< Index within the run. */
  size_t heap_before; /**< Heap size before. */
  size_t heap_after;  /**< Heap size after. */
  bool emitted;       /**< Pop appended to the output. */
} datamunge_algorithms_MergeHeapStep;

/** @brief Work counters (C++: MergeWork). */
typedef struct datamunge_algorithms_MergeWork {
  size_t input_values;         /**< Total input values N. */
  size_t pushes;               /**< Heap pushes (N). */
  size_t pops;                 /**< Heap pops (N). */
  size_t node_comparisons;     /**< Tuple comparisons. */
  size_t emitted;              /**< Output values. */
  size_t discarded_duplicates; /**< Deduplicated pops. */
  size_t peak_heap;            /**< Maximum heap size. */
} datamunge_algorithms_MergeWork;

/** @brief Merge output. Release with datamunge_algorithms_MergeAnalysis_free(). */
typedef struct datamunge_algorithms_MergeAnalysis {
  int* values;                         /**< Sorted output (library-allocated). */
  size_t value_count;                  /**< Number of values. */
  datamunge_algorithms_MergeWork work; /**< Work. */
} datamunge_algorithms_MergeAnalysis;

/** @brief Complete record. Release with datamunge_algorithms_MergeTrace_free(). */
typedef struct datamunge_algorithms_MergeTrace {
  datamunge_algorithms_MergeRun* lists;      /**< Copies of the runs (each library-allocated). */
  size_t list_count;                         /**< Number of runs. */
  int* values;                               /**< Output. */
  size_t value_count;                        /**< Number of output values. */
  datamunge_algorithms_MergeWork work;       /**< Work. */
  datamunge_algorithms_MergeHeapStep* steps; /**< Heap operations. */
  size_t step_count;                         /**< Number of steps. */
  size_t captured_entries;                   /**< K + N + operations. */
} datamunge_algorithms_MergeTrace;

/** @brief Stable merge of two sorted runs (ties take a first).
 *  @param a First run.
 *  @param na Length of a.
 *  @param b Second run.
 *  @param nb Length of b.
 *  @param out Receives na + nb values (library-allocated, release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("merge unsorted run"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_simple_merge(const int* a, size_t na, const int* b, size_t nb,
                                                                   int** out);

/** @brief K-way heap merge.
 *  @param lists Runs.
 *  @param k Number of runs.
 *  @param unique Drop values equal to the previous output.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("merge unsorted run"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_k_way_merge_analyze(const datamunge_algorithms_MergeRun* lists,
                                                                          size_t k, bool unique,
                                                                          datamunge_algorithms_MergeAnalysis* out);

/** @brief K-way heap merge with capture.
 *  @param lists Runs.
 *  @param k Number of runs.
 *  @param unique Drop values equal to the previous output.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("merge trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_k_way_merge_trace(const datamunge_algorithms_MergeRun* lists,
                                                                        size_t k, bool unique, size_t max_entries,
                                                                        datamunge_algorithms_MergeTrace* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MergeAnalysis_free(datamunge_algorithms_MergeAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MergeTrace_free(datamunge_algorithms_MergeTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MERGE_H */
