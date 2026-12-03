/** @file patience_sort.h
 *  @brief Patience sort: leftmost greater-or-equal pile dealing and min-heap pile merging,
 *         with the integer deal/pile/extraction history.
 *
 *  C++: datamunge/algorithms/patience_sort.hpp wraps this API (datamunge::algorithms::
 *  patience_sort for int, std::int64_t, float and double; patience_sort_trace).
 *
 *  Reference: Aldous and Diaconis (1999), Longest Increasing Subsequences: From Patience
 *  Sorting to the Baik-Deift-Johansson Theorem, doi:10.1090/S0273-0979-99-00796-X.
 */
#ifndef DATAMUNGE_ALGORITHMS_PATIENCE_SORT_H
#define DATAMUNGE_ALGORITHMS_PATIENCE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One deal decision; its post-deal pile tops are trace->tops[tops_offset ..
 *         tops_offset + tops_size). */
typedef struct datamunge_algorithms_PatienceDeal {
  int value;          /**< Incoming value. */
  size_t pile;        /**< Leftmost pile with top >= value, or the new pile. */
  size_t comparisons; /**< Binary-search top comparisons. */
  size_t tops_offset; /**< First top in the trace's tops pool. */
  size_t tops_size;   /**< Number of piles after the deal. */
} datamunge_algorithms_PatienceDeal;

/** @brief Deal history, complete piles, heap-source ids and sorted output. Release with
 *         datamunge_algorithms_PatienceTrace_free(). */
typedef struct datamunge_algorithms_PatienceTrace {
  int* sorted;                               /**< Nondecreasing output (size values). */
  size_t size;                               /**< Number of values. */
  datamunge_algorithms_PatienceDeal* deals;  /**< One per value, in input order. */
  int* tops;                                 /**< Pool of post-deal pile tops. */
  size_t tops_size;                          /**< Entries in the pool. */
  int* pile_values;                          /**< Pile contents, pile by pile, bottom to top (size values). */
  size_t* pile_offsets;                      /**< Pile p is pile_values[pile_offsets[p] .. pile_offsets[p+1]). */
  size_t pile_count;                         /**< Number of piles. */
  size_t* extracted_piles;                   /**< Pile id of each heap pop (size entries). */
} datamunge_algorithms_PatienceTrace;

/** @brief Sorts @p n ints ascending in place (unstable; NaN-free total order).
 *  @param a Values.
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY (then @p a is unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_patience_sort_i32(int* a, size_t n);
/** @brief As datamunge_algorithms_patience_sort_i32() for int64_t.
 *  @param a Values.
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_patience_sort_i64(int64_t* a, size_t n);
/** @brief As datamunge_algorithms_patience_sort_i32() for double (NaN gives an unspecified order).
 *  @param a Values.
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_patience_sort_f64(double* a, size_t n);
/** @brief As datamunge_algorithms_patience_sort_i32() for float (NaN gives an unspecified order).
 *  @param a Values.
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_patience_sort_f32(float* a, size_t n);

/** @brief Patience-sorts a copy of @p a, recording deals, piles, heap pops and the output.
 *  @param a Values.
 *  @param n Number of values.
 *  @param max_entries Cap on retained deals, tops, pile values, piles, pops and sorted values;
 *         zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("patience history cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_patience_sort_trace(const int* a, size_t n, size_t max_entries,
                                                                          datamunge_algorithms_PatienceTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PatienceTrace_free(datamunge_algorithms_PatienceTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PATIENCE_SORT_H */
