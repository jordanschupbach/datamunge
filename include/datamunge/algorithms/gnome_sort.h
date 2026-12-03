/** @file gnome_sort.h
 *  @brief Stable integer gnome sort with work counts, pointer-step records and adjacent-sort
 *         input families.
 *
 *  One pointer i starts at 0: at i == 0 or a[i-1] <= a[i] it moves forward, otherwise the pair
 *  is swapped and it moves back. Equal keys are never exchanged, so the sort is stable.
 *
 *  C++: datamunge/algorithms/gnome_sort.hpp wraps this API.
 *
 *  Reference: Sarbazi-Azad (2000), Stupid sort: a new sorting algorithm, Newsletter of the
 *  Computing Science Department, University of Glasgow.
 */
#ifndef DATAMUNGE_ALGORITHMS_GNOME_SORT_H
#define DATAMUNGE_ALGORITHMS_GNOME_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts. */
typedef struct datamunge_algorithms_GnomeSortWork {
  size_t visits;          /**< Loop bodies. */
  size_t key_comparisons; /**< Evaluations of left <= right. */
  size_t swaps;           /**< Adjacent exchanges. */
  size_t forward_steps;   /**< Pointer increments. */
  size_t backward_steps;  /**< Pointer decrements. */
  size_t boundary_visits; /**< Visits at index 0. */
} datamunge_algorithms_GnomeSortWork;

/** @brief Sorted values with stable identities. Release with datamunge_algorithms_GnomeSortRun_free(). */
typedef struct datamunge_algorithms_GnomeSortRun {
  int* output;                             /**< Nondecreasing values. */
  size_t* original_indices;                /**< Original positions in final order. */
  size_t count;                            /**< Number of values. */
  datamunge_algorithms_GnomeSortWork work; /**< Counts. */
} datamunge_algorithms_GnomeSortRun;

/** @brief Record kinds. */
typedef enum datamunge_algorithms_GnomeSortEventKind {
  DATAMUNGE_ALGORITHMS_GNOME_SORT_INITIAL = 0, /**< Before all visits. */
  DATAMUNGE_ALGORITHMS_GNOME_SORT_STEP = 1,    /**< One loop body. */
  DATAMUNGE_ALGORITHMS_GNOME_SORT_STOP = 2     /**< After all visits (pointers equal n). */
} datamunge_algorithms_GnomeSortEventKind;

/** @brief One record. */
typedef struct datamunge_algorithms_GnomeSortEvent {
  datamunge_algorithms_GnomeSortEventKind kind; /**< Kind. */
  size_t ordinal;                               /**< Zero-based visit (0 for metadata). */
  size_t index_before;                          /**< Pointer before. */
  size_t index_after;                           /**< Pointer after. */
  bool compared;                                /**< A key comparison occurred. */
  bool swapped;                                 /**< An exchange occurred. */
  int left;                                     /**< Left value before the comparison. */
  int right;                                    /**< Right value before the comparison. */
  size_t left_original_index;                   /**< Identity of left. */
  size_t right_original_index;                  /**< Identity of right. */
} datamunge_algorithms_GnomeSortEvent;

/** @brief Run and records. Release with datamunge_algorithms_GnomeSortTrace_free(). */
typedef struct datamunge_algorithms_GnomeSortTrace {
  datamunge_algorithms_GnomeSortRun run;       /**< The run. */
  datamunge_algorithms_GnomeSortEvent* events; /**< Initial, steps and stop. */
  size_t event_count;                          /**< Number of records. */
} datamunge_algorithms_GnomeSortTrace;

/** @brief Four controlled inputs of length n. Release with datamunge_algorithms_AdjacentSortInputs_free(). */
typedef struct datamunge_algorithms_AdjacentSortInputs {
  int* ascending;          /**< 0..n-1. */
  int* descending;         /**< n-1..0. */
  int* adjacent_inversion; /**< Ascending with the middle adjacent pair swapped (n >= 2). */
  int* last_minimum;       /**< 1..n-1 then 0. */
  size_t count;            /**< n. */
} datamunge_algorithms_AdjacentSortInputs;

/** @brief Releases @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GnomeSortRun_free(datamunge_algorithms_GnomeSortRun* r);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GnomeSortTrace_free(datamunge_algorithms_GnomeSortTrace* t);
/** @brief Releases @p a and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_AdjacentSortInputs_free(datamunge_algorithms_AdjacentSortInputs* a);

/** @brief Sorts @p a (length n) in place. */
DATAMUNGE_C_API void datamunge_algorithms_gnome_sort(int* a, size_t n);
/** @brief Sorts a copy of @p a with identities and counts.
 *  @return DATAMUNGE_OVERFLOW if a counter overflows; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gnome_sort_run(const int* a, size_t n,
                                                                     datamunge_algorithms_GnomeSortRun* out);
/** @brief Sorts a copy recording every step (max_records 0 disables the quota).
 *  @return DATAMUNGE_LENGTH_ERROR when the next record exceeds the quota; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gnome_sort_trace(const int* a, size_t n, size_t max_records,
                                                                       datamunge_algorithms_GnomeSortTrace* out);
/** @brief The four input families (max_values 0 disables the 4n quota).
 *  @return DATAMUNGE_LENGTH_ERROR if n-1 exceeds INT_MAX, 4n overflows or exceeds the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adjacent_sort_inputs(size_t n, size_t max_values,
                                                                           datamunge_algorithms_AdjacentSortInputs* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GNOME_SORT_H */
