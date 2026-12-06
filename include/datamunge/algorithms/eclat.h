/** @file eclat.h
 *  @brief Vertical tidsets and iterative frequent itemset mining (C++: eclat.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_ECLAT_H
#define DATAMUNGE_ALGORITHMS_ECLAT_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed transaction row views, including empty and repeated rows. */
typedef struct datamunge_algorithms_Transactions {
  const datamunge_cvec_sz* rows;  /**< One view per transaction. */
  size_t                   count; /**< Number of supplied transactions. */
} datamunge_algorithms_Transactions;

/** @brief Observed item and ascending unique transaction indices. */
typedef struct datamunge_algorithms_ItemTidset {
  size_t            item; /**< Opaque item identifier. */
  datamunge_cvec_sz tids; /**< View into the owning vertical database. */
} datamunge_algorithms_ItemTidset;

/** @brief Owned vertical database in ascending order by item. */
typedef struct datamunge_algorithms_VerticalTidsets {
  datamunge_algorithms_ItemTidset* items;   /**< One record per observed item. */
  size_t                           count;   /**< Number of item records. */
  size_t*                          storage; /**< Owning buffer for all transaction indices. */
} datamunge_algorithms_VerticalTidsets;

/** @brief Build ascending vertical tidsets while deduplicating occurrences within each basket.
 *  @param transactions Borrowed baskets.
 *  @param out Receives the owned vertical database on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vertical_tidsets(
    datamunge_algorithms_Transactions     transactions,
    datamunge_algorithms_VerticalTidsets* out);

/** @brief Release the vertical database and reset the record.
 *  @param tidsets Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_VerticalTidsets_free(
    datamunge_algorithms_VerticalTidsets* tidsets);

/** @brief Owned frequent itemset in ascending item order. */
typedef struct datamunge_algorithms_FrequentItemset {
  size_t* items;   /**< Owned item identifiers. */
  size_t  count;   /**< Number of item identifiers. */
  size_t  support; /**< Transaction support of this set. */
} datamunge_algorithms_FrequentItemset;

/** @brief Checked work counters from the executing Eclat traversal. */
typedef struct datamunge_algorithms_EclatWork {
  size_t transactions;        /**< Original transaction count. */
  size_t raw_items;           /**< Original occurrences before deduplication. */
  size_t incidences;          /**< Original occurrences after deduplication. */
  size_t frequent_singletons; /**< Observed roots admitted at this support threshold. */
  size_t intersections;       /**< Actual merging attempts, including failures. */
  size_t intersection_steps;  /**< Paired-head iterations across all attempts. */
  size_t matched_tids;        /**< Total lengths of actual intersection results. */
  size_t emitted_itemsets;    /**< Number of frequent nonempty sets visited. */
  size_t peak_frames;         /**< Maximum live traversal depth. */
} datamunge_algorithms_EclatWork;

/** @brief Canonical result and summary from the same execution. */
typedef struct datamunge_algorithms_EclatResult {
  datamunge_algorithms_FrequentItemset*
         itemsets; /**< Owned frequent sets sorted by size and then lexicographically. */
  size_t count;    /**< Number of frequent sets. */
  datamunge_algorithms_EclatWork work; /**< Actual counters. */
  size_t singleton_count;              /**< Number of observed roots, including infrequent roots. */
  size_t captured_entries; /**< Retained logical history units, or zero without capture. */
} datamunge_algorithms_EclatResult;

/** @brief Actual singleton or intersection state. Views are valid during the observer call. */
typedef struct datamunge_algorithms_EclatState {
  datamunge_cvec_sz items;    /**< Sorted item identifiers. */
  datamunge_cvec_sz tids;     /**< Sorted unique transaction indices. */
  size_t            left;     /**< Earlier left operand id, or SIZE_MAX for a root. */
  size_t            right;    /**< Earlier right operand id, or SIZE_MAX for a root. */
  size_t            steps;    /**< Actual paired-head iterations, zero for a root. */
  bool              frequent; /**< Whether support meets the threshold. */
} datamunge_algorithms_EclatState;

/** @brief Optional observation of the actual creation and visitation order.
 *  Each function can return an error to stop the mining operation. */
typedef struct datamunge_algorithms_EclatObserver {
  datamunge_status (*state)(void* user, const datamunge_algorithms_EclatState* state);
  /**< Called as a state is created, including infrequent attempts. Its id is the zero-based
   * callback index. */
  datamunge_status (*emit)(void* user, size_t state);
  /**< Called with the previously created state's id when a frequent set is visited. */
  void* user; /**< Context passed to both callbacks. */
} datamunge_algorithms_EclatObserver;

/** @brief Add the next raw transaction length to a running trace entry count.
 *  @param count Running count, initialized to the number of baskets.
 *  @param length Raw length of the next basket.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_INLINE datamunge_status datamunge_algorithms_eclat_trace_add_entries(size_t* count, size_t length) {
  if (length > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eclat count overflow");
  *count += length;
  return DATAMUNGE_OK;
}

/** @brief Count the raw transactions and item occurrences without allocation.
 *  @param transactions Borrowed baskets.
 *  @param out Receives the exact base trace charge.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eclat_trace_base_entries(
    datamunge_algorithms_Transactions transactions,
    size_t*                           out);

/** @brief Mine sorted vertical intersections using explicit traversal frames.
 *  @param transactions Borrowed baskets; repeated items count once per row.
 *  @param threshold Absolute support threshold. Zero includes zero-support subsets of the observed
 * universe.
 *  @param max_entries Logical history quota when observing, or zero for unlimited.
 *  @param observe Optional state and emission observer; NULL disables history accounting.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eclat(
    datamunge_algorithms_Transactions         transactions,
    size_t                                    threshold,
    size_t                                    max_entries,
    const datamunge_algorithms_EclatObserver* observe,
    datamunge_algorithms_EclatResult*         out);

/** @brief Release an owned Eclat result and reset the record.
 *  @param result Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_EclatResult_free(
    datamunge_algorithms_EclatResult* result);

DATAMUNGE_C_END
#endif
