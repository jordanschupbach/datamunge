/** @file sorted_search.h
 *  @brief Fibonacci search over nondecreasing int arrays and Eytzinger (breadth-first complete
 *         tree) layouts with exact-match search, each with optional probe traces.
 *
 *  C++: datamunge/algorithms/sorted_search.hpp wraps this API (datamunge::algorithms::
 *  fibonacci_search*, eytzinger_*).
 *
 *  References: J. Kiefer (1953), Sequential minimax search for a maximum, Proceedings of the AMS
 *  4(3), 502-506; D. E. Ferguson (1960), Fibonaccian searching, Communications of the ACM 3(12), 648;
 *  P.-V. Khuong and P. Morin (2017), Array layouts for comparison-based searching, ACM Journal of
 *  Experimental Algorithmics 22, 1.3.
 */
#ifndef DATAMUNGE_ALGORITHMS_SORTED_SEARCH_H
#define DATAMUNGE_ALGORITHMS_SORTED_SEARCH_H

#include <datamunge/algorithms/search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Initial covering Fibonacci sizes for a length. */
typedef struct datamunge_algorithms_FibonacciSearchSchedule {
  size_t length;       /**< Input length. */
  size_t small;        /**< F(k-2), zero for empty input. */
  size_t middle;       /**< F(k-1), zero for empty input. */
  size_t large;        /**< Smallest covering F(k), zero for empty input. */
  size_t growth_steps; /**< Additions while finding the covering size. */
} datamunge_algorithms_FibonacciSearchSchedule;

/** @brief Search answer with its schedule and work. */
typedef struct datamunge_algorithms_FibonacciSearchOutcome {
  datamunge_algorithms_SearchResult result;              /**< Found flag, index and probe count. */
  datamunge_algorithms_FibonacciSearchSchedule schedule; /**< Initial schedule. */
  size_t comparisons;                                    /**< Primitive key-value comparisons. */
  size_t transitions;                                    /**< Nonmatching main-loop updates. */
} datamunge_algorithms_FibonacciSearchOutcome;

/** @brief One inspection of a Fibonacci search trace. */
typedef struct datamunge_algorithms_FibonacciSearchProbe {
  size_t small_before;     /**< F(k-2) before. */
  size_t middle_before;    /**< F(k-1) before. */
  size_t large_before;     /**< F(k) before. */
  ptrdiff_t offset_before; /**< Eliminated-prefix index before (-1 initially). */
  size_t index;            /**< Inspected position. */
  int value;               /**< Value read. */
  int decision;            /**< +1 upper, -1 lower, 0 match, 2 final equality-only miss. */
  size_t comparisons;      /**< Key-value tests at this inspection (1 or 2). */
  bool final_check;        /**< The one-element equality fallback. */
  size_t small_after;      /**< F(k-2) after. */
  size_t middle_after;     /**< F(k-1) after. */
  size_t large_after;      /**< F(k) after. */
  ptrdiff_t offset_after;  /**< Eliminated-prefix index after. */
} datamunge_algorithms_FibonacciSearchProbe;

/** @brief Fibonacci search trace. Release the members with datamunge_algorithms_FibonacciSearchTrace_free(). */
typedef struct datamunge_algorithms_FibonacciSearchTrace {
  int key;                                             /**< Query key. */
  datamunge_algorithms_FibonacciSearchOutcome outcome; /**< Answer and work. */
  datamunge_algorithms_FibonacciSearchProbe* probes;   /**< Inspections in order. */
  size_t probe_count;                                  /**< Number of inspections. */
  size_t captured_entries;                             /**< Recorded probes (equals probe_count). */
} datamunge_algorithms_FibonacciSearchTrace;

/** @brief One assignment of an Eytzinger layout construction. */
typedef struct datamunge_algorithms_EytzingerPlacement {
  size_t sorted_index; /**< Source rank. */
  size_t layout_index; /**< Destination in the breadth-first layout. */
  int value;           /**< Assigned value. */
} datamunge_algorithms_EytzingerPlacement;

/** @brief Layout with its assignments. Release with datamunge_algorithms_EytzingerLayoutTrace_free(). */
typedef struct datamunge_algorithms_EytzingerLayoutTrace {
  int* layout;                                         /**< Breadth-first complete-tree values (size entries). */
  datamunge_algorithms_EytzingerPlacement* placements; /**< Assignments in source-rank order (size entries). */
  size_t size;                                         /**< Input length. */
  size_t captured_entries;                             /**< Recorded placements (equals size). */
} datamunge_algorithms_EytzingerLayoutTrace;

/** @brief One inspection of an Eytzinger search. */
typedef struct datamunge_algorithms_EytzingerProbe {
  size_t index;         /**< Inspected layout position. */
  int value;            /**< Value read. */
  int direction;        /**< -1 left, 0 match, +1 right. */
  ptrdiff_t next_index; /**< Chosen existing child, -1 at termination. */
} datamunge_algorithms_EytzingerProbe;

/** @brief Eytzinger search trace. Release the members with datamunge_algorithms_EytzingerSearchTrace_free(). */
typedef struct datamunge_algorithms_EytzingerSearchTrace {
  int key;                                   /**< Query key. */
  size_t layout_size;                        /**< Layout length. */
  datamunge_algorithms_SearchResult result;  /**< Match position (or -1) and probe count. */
  datamunge_algorithms_EytzingerProbe* probes; /**< Inspections in order. */
  size_t probe_count;                          /**< Number of inspections. */
  size_t captured_entries;                     /**< Recorded probes (equals probe_count). */
} datamunge_algorithms_EytzingerSearchTrace;

/** @brief Releases a trace's members and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FibonacciSearchTrace_free(datamunge_algorithms_FibonacciSearchTrace* trace);
/** @brief Releases a trace's members and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EytzingerLayoutTrace_free(datamunge_algorithms_EytzingerLayoutTrace* trace);
/** @brief Releases a trace's members and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EytzingerSearchTrace_free(datamunge_algorithms_EytzingerSearchTrace* trace);

/** @brief Smallest Fibonacci number covering @p n, with its predecessors.
 *  @param n Length.
 *  @param[out] out The schedule.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Fibonacci search positions exceed signed index domain",
 *          "Fibonacci search schedule overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_search_schedule(
    size_t n, datamunge_algorithms_FibonacciSearchSchedule* out);

/** @brief Fibonacci search of nondecreasing @p a for @p key.
 *  @param a Values (sortedness unchecked).
 *  @param n Number of values.
 *  @param key Query.
 *  @param[out] out Answer and work.
 *  @return DATAMUNGE_OK; the schedule errors. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_search_work(
    const int* a, size_t n, int key, datamunge_algorithms_FibonacciSearchOutcome* out);

/** @brief As datamunge_algorithms_fibonacci_search_work(), recording every inspection.
 *  @param a Values.
 *  @param n Number of values.
 *  @param key Query.
 *  @param max_entries Probe-record cap (0 disables).
 *  @param[out] out The trace; untouched on error.
 *  @return DATAMUNGE_OK; the schedule errors; DATAMUNGE_LENGTH_ERROR ("Fibonacci search capture limit
 *          exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fibonacci_search_trace(
    const int* a, size_t n, int key, size_t max_entries, datamunge_algorithms_FibonacciSearchTrace* out);

/** @brief Breadth-first complete-tree permutation of nondecreasing @p sorted.
 *  @param sorted Values.
 *  @param n Number of values.
 *  @param[out] out Caller buffer of @p n values.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Eytzinger positions exceed signed index range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eytzinger_layout(const int* sorted, size_t n, int* out);

/** @brief As datamunge_algorithms_eytzinger_layout(), recording every assignment.
 *  @param sorted Values.
 *  @param n Number of values.
 *  @param max_entries Placement-record cap (0 disables).
 *  @param[out] out The trace; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Eytzinger positions exceed signed index range",
 *          "Eytzinger optional capture exceeds record limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eytzinger_layout_trace(
    const int* sorted, size_t n, size_t max_entries, datamunge_algorithms_EytzingerLayoutTrace* out);

/** @brief Exact-match search of a breadth-first layout (equality tested first).
 *  @param layout Layout values.
 *  @param n Number of values.
 *  @param key Query.
 *  @param[out] out Match position (or -1) and probe count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Eytzinger positions exceed signed index range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eytzinger_search(const int* layout, size_t n, int key,
                                                                       datamunge_algorithms_SearchResult* out);

/** @brief As datamunge_algorithms_eytzinger_search(), recording every inspection.
 *  @param layout Layout values.
 *  @param n Number of values.
 *  @param key Query.
 *  @param max_entries Probe-record cap (0 disables).
 *  @param[out] out The trace; untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Eytzinger positions exceed signed index range",
 *          "Eytzinger optional capture exceeds record limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eytzinger_search_trace(
    const int* layout, size_t n, int key, size_t max_entries, datamunge_algorithms_EytzingerSearchTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SORTED_SEARCH_H */
