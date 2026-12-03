/** @file library_sort.h
 *  @brief Library sort (gapped insertion sort) on a fixed shelf of 2 n + 2 slots.
 *
 *  Each value is placed after the last occupied slot holding a value <= it, found by a binary
 *  search over occupied slots; an occupied target run is shifted right into the next gap.
 *
 *  C++: datamunge/algorithms/library_sort.hpp wraps this API (datamunge::algorithms::library_sort,
 *  library_sort_analyze, library_sort_trace, library_sort_demo_input).
 *
 *  Reference: M. A. Bender, M. Farach-Colton and M. A. Mosteiro (2006), Insertion sort is
 *  O(n log n), Theory of Computing Systems 39(3), 391-397.
 */
#ifndef DATAMUNGE_ALGORITHMS_LIBRARY_SORT_H
#define DATAMUNGE_ALGORITHMS_LIBRARY_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief How a value was placed. */
typedef enum datamunge_algorithms_LibrarySortPlacement {
  DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SEED = 0,       /**< First value at the shelf midpoint. */
  DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_DIRECT = 1,     /**< Desired slot was empty. */
  DATAMUNGE_ALGORITHMS_LIBRARY_SORT_PLACEMENT_SHIFT_RIGHT = 2 /**< Occupied run shifted right into a gap. */
} datamunge_algorithms_LibrarySortPlacement;

/** @brief Work counters. */
typedef struct datamunge_algorithms_LibrarySortWork {
  size_t capacity;          /**< Shelf slots 2 n + 2 (0 for n <= 1). */
  size_t search_iterations; /**< Predecessor-search iterations. */
  size_t comparisons;       /**< Occupied value <= new value comparisons. */
  size_t occupancy_reads;   /**< Occupancy tests. */
  size_t shift_writes;      /**< Slot pairs moved. */
  size_t placements;        /**< Values placed (0 for n <= 1). */
  size_t output_slots;      /**< Slots scanned for the output. */
} datamunge_algorithms_LibrarySortWork;

/** @brief One placement. */
typedef struct datamunge_algorithms_LibrarySortInsertion {
  size_t input_index;                             /**< Input index. */
  int value;                                      /**< Value. */
  ptrdiff_t predecessor;                          /**< Last occupied slot with value <= it, or -1. */
  size_t target;                                  /**< Final slot. */
  size_t gap;                                     /**< Empty slot used. */
  datamunge_algorithms_LibrarySortPlacement kind; /**< Branch. */
  size_t moved;                                   /**< Slot pairs moved. */
} datamunge_algorithms_LibrarySortInsertion;

/** @brief Complete run. Release with datamunge_algorithms_LibrarySortTrace_free().
 *
 *  Shelf k (k values inserted) occupies slots[k capacity .. (k + 1) capacity) and the same range
 *  of occupied. */
typedef struct datamunge_algorithms_LibrarySortTrace {
  int* values;                                           /**< Sorted values (count entries). */
  size_t count;                                          /**< Input length. */
  datamunge_algorithms_LibrarySortWork work;             /**< Counters. */
  datamunge_algorithms_LibrarySortInsertion* insertions; /**< Placements (count when count >= 2). */
  size_t insertion_count;                                /**< Number of placements. */
  size_t capacity;                                       /**< Slots per shelf. */
  size_t shelf_count;                                    /**< Shelves (count + 1 when count >= 2, else 0). */
  int* slots;                                            /**< Stored values per shelf (0 placeholders). */
  unsigned char* occupied;                               /**< Occupancy flags per shelf. */
  size_t captured_entries;                               /**< Conservative record count. */
} datamunge_algorithms_LibrarySortTrace;

/** @brief Sorts ascending.
 *  @param input Values.
 *  @param n Their count.
 *  @param values Caller buffer for n sorted values (may alias nothing in @p input).
 *  @param work Optional counters.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("library sort signed shelf geometry", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_library_sort_analyze(const int* input, size_t n, int* values,
                                                                           datamunge_algorithms_LibrarySortWork* work);

/** @brief Sorts with every placement and shelf recorded.
 *  @param input Values.
 *  @param n Their count.
 *  @param max_entries Conservative record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_library_sort_analyze(), plus DATAMUNGE_LENGTH_ERROR ("library sort complete
 *          capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_library_sort_trace(const int* input, size_t n,
                                                                         size_t max_entries,
                                                                         datamunge_algorithms_LibrarySortTrace* out);

/** @brief Deterministic LCG fixture of values in [0, 100).
 *  @param count Length (C++ default 40).
 *  @param seed Seed (C++ default 20240501).
 *  @param out Receives the library-allocated values (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("library sort fixture geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_library_sort_demo_input(size_t count, uint32_t seed, int** out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LibrarySortTrace_free(datamunge_algorithms_LibrarySortTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LIBRARY_SORT_H */
