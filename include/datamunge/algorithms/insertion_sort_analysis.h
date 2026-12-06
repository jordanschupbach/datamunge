/** @file insertion_sort_analysis.h
 *  @brief Complete insertion-sort workloads and diagrams of actual insertion steps. */
#ifndef DATAMUNGE_ALGORITHMS_INSERTION_SORT_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_INSERTION_SORT_ANALYSIS_H

#include <datamunge/algorithms/insertion_sort.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Shuffle one admitted input in place using the supplied evolving stream.
 *  @param user Caller context.
 *  @param values Mutable source permutation [0,n).
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (
    *datamunge_algorithms_InsertionShuffle)(void* user, int* values, size_t n);

/** @brief One original workload and its three actual measured work records. */
typedef struct datamunge_algorithms_InsertionSortProfileRow {
  size_t                                 n;        /**< Input size. */
  const int*                             shuffled; /**< Borrowed row over profile-owned storage. */
  datamunge_algorithms_InsertionSortWork random;   /**< Work on the supplied shuffle. */
  datamunge_algorithms_InsertionSortWork sorted;   /**< Work on ascending [0,n). */
  datamunge_algorithms_InsertionSortWork reversed; /**< Work on descending [0,n). */
} datamunge_algorithms_InsertionSortProfileRow;

/** @brief Owned complete workload output. */
typedef struct datamunge_algorithms_InsertionSortProfile {
  datamunge_algorithms_InsertionSortProfileRow* rows;  /**< Work records in size order. */
  size_t                                        count; /**< Number of workload rows. */
  int* shuffled; /**< Contiguous storage for recorded permutations. */
} datamunge_algorithms_InsertionSortProfile;

/** @brief Admit all workloads, then measure sorted, reversed, and caller-shuffled inputs.
 *  @param maximum Largest permitted size, at most INT_MAX.
 *  @param step Positive size increment.
 *  @param max_values Complete retained value cap, or zero to disable.
 *  @param shuffle Shuffle callback, required if at least one input size is admitted.
 *  @param user Callback context.
 *  @param out Receives an owned profile, released with
 * datamunge_algorithms_InsertionSortProfile_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_insertion_sort_example_profile(
    size_t                                     maximum,
    size_t                                     step,
    size_t                                     max_values,
    datamunge_algorithms_InsertionShuffle      shuffle,
    void*                                      user,
    datamunge_algorithms_InsertionSortProfile* out);

/** @brief Release and clear the profile.
 *  @param profile Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_InsertionSortProfile_free(
    datamunge_algorithms_InsertionSortProfile* profile);

/** @brief Borrow complete snapshots of the displayed actual insertion boundary. */
typedef struct datamunge_algorithms_InsertionSortStepView {
  const int*    before;         /**< Actual values before the insertion. */
  size_t        before_count;   /**< Number of before values. */
  const int*    after;          /**< Actual values after the insertion. */
  size_t        after_count;    /**< Number of after values. */
  const size_t* identities;     /**< Original identities after the insertion. */
  size_t        identity_count; /**< Number of identities. */
} datamunge_algorithms_InsertionSortStepView;

/** @brief Validate an actual insertion and draw its original, key, and after snapshots.
 *  @param original Borrowed original values.
 *  @param n Original value count.
 *  @param step Borrowed insertion metadata, or NULL for an absent record.
 *  @param index Zero-based recorded step index.
 *  @param states Borrowed before/after values and after identities.
 *  @param max_elements Complete display cap, or zero to disable.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_insertion_sort_step_diagram(
    const int*                                    original,
    size_t                                        n,
    const datamunge_algorithms_InsertionSortStep* step,
    size_t                                        index,
    datamunge_algorithms_InsertionSortStepView    states,
    size_t                                        max_elements,
    datamunge_plot_Diagram**                      out);

DATAMUNGE_C_END
#endif
