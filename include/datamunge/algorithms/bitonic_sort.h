/** @file bitonic_sort.h
 *  @brief The canonical arbitrary-length bitonic sorting network: topology, sorting and traces.
 *
 *  Sorting recursively sorts the halves in opposite directions and merges them; a merge of n
 *  wires compares i with i + s (s the largest power of two below n) and recurses on [0, s) and
 *  [s, n). A comparator exchanges when ascending == (v[first] > v[second]).
 *
 *  C++: datamunge/algorithms/bitonic_sort.hpp wraps this API (its generic bitonic_sort<T>
 *  template applies the same network to any ordered type).
 *
 *  Reference: Batcher (1968), Sorting networks and their applications; H. W. Lang, Bitonic
 *  sorting network for n not a power of 2.
 */
#ifndef DATAMUNGE_ALGORITHMS_BITONIC_SORT_H
#define DATAMUNGE_ALGORITHMS_BITONIC_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A compare/exchange between wires first < second. */
typedef struct datamunge_algorithms_BitonicComparator {
  size_t first;   /**< First (smaller) wire. */
  size_t second;  /**< Second wire. */
  bool ascending; /**< Whether first receives the smaller value. */
  size_t stage;   /**< Zero-based dependency layer. */
} datamunge_algorithms_BitonicComparator;

/** @brief One recorded integer comparison. */
typedef struct datamunge_algorithms_BitonicStep {
  datamunge_algorithms_BitonicComparator comparator; /**< Wires, direction and stage. */
  int first_before;  /**< First wire value before. */
  int second_before; /**< Second wire value before. */
  int first_after;   /**< First wire value after. */
  int second_after;  /**< Second wire value after. */
  bool swapped;      /**< Whether the values were exchanged. */
} datamunge_algorithms_BitonicStep;

/** @brief Sorted output and chronological comparisons. Release with
 *         datamunge_algorithms_BitonicTrace_free(). */
typedef struct datamunge_algorithms_BitonicTrace {
  int* output;                             /**< Sorted values (size of the input; NULL when empty). */
  size_t size;                             /**< Number of values. */
  datamunge_algorithms_BitonicStep* steps; /**< Comparisons in sequential execution order. */
  size_t step_count;                       /**< Number of steps. */
  size_t stages;                           /**< Dependency depth. */
} datamunge_algorithms_BitonicTrace;

/** @brief The comparator schedule for a number of wires, grouped by nondecreasing stage
 *         (generation order within a stage).
 *  @param wires Number of wires (0 and 1 give no comparators).
 *  @param out Receives the comparators (datamunge_alloc; release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @param stages Receives the number of stages.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitonic_network(size_t wires,
                                                                      datamunge_algorithms_BitonicComparator** out,
                                                                      size_t* count, size_t* stages);

/** @brief Sorts ints ascending in place with the network.
 *  @param values The values.
 *  @param n Their number.
 *  @return The dependency depth. */
DATAMUNGE_C_API size_t datamunge_algorithms_bitonic_sort_int(int* values, size_t n);

/** @brief Sorts doubles in place with the network (comparisons use >, so NaNs never exchange
 *         against them; the result is sorted only for NaN-free input).
 *  @param values The values.
 *  @param n Their number.
 *  @return The dependency depth. */
DATAMUNGE_C_API size_t datamunge_algorithms_bitonic_sort_double(double* values, size_t n);

/** @brief Sorts a copy of ints, recording every comparison.
 *  @param values The input (unchanged).
 *  @param n Their number.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bitonic_sort_trace(const int* values, size_t n,
                                                                         datamunge_algorithms_BitonicTrace* out);

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BitonicTrace_free(datamunge_algorithms_BitonicTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BITONIC_SORT_H */
