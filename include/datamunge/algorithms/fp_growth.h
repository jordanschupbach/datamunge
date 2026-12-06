/** @file fp_growth.h
 *  @brief Weighted FP-tree construction and iterative conditional pattern mining. */
#ifndef DATAMUNGE_ALGORITHMS_FP_GROWTH_H
#define DATAMUNGE_ALGORITHMS_FP_GROWTH_H

#include <datamunge/algorithms/eclat.h>
#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief One node in creation order. Root is node zero regardless of its item id. */
typedef struct datamunge_algorithms_FPGrowthNode {
  size_t item;   /**< Opaque item id, SIZE_MAX at root. */
  size_t count;  /**< Weighted prefix count, zero at root. */
  size_t parent; /**< Parent node index, SIZE_MAX at root. */
} datamunge_algorithms_FPGrowthNode;

/** @brief Header entry in ascending item order, with links in node creation order. */
typedef struct datamunge_algorithms_FPGrowthHeader {
  size_t            item;  /**< Actual item id. */
  datamunge_cvec_sz nodes; /**< Borrowed node indices. */
} datamunge_algorithms_FPGrowthHeader;

/** @brief Callback-only view of an actual built tree. */
typedef struct datamunge_algorithms_FPGrowthTree {
  datamunge_cvec_sz prefix; /**< Actual DFS suffix sequence. */
  datamunge_cvec_sz order;  /**< Descending support, then ascending item id. */
  const datamunge_algorithms_FPGrowthNode* nodes; /**< Creation-order node records. */
  size_t node_count;                              /**< Number of nodes, including the dummy root. */
  const datamunge_algorithms_FPGrowthHeader* headers;      /**< Headers in ascending item order. */
  size_t                                     header_count; /**< Number of headers. */
} datamunge_algorithms_FPGrowthTree;

/** @brief One actual conditional path, also used internally for a weighted basket. */
typedef struct datamunge_algorithms_FPGrowthPath {
  datamunge_cvec_sz items;  /**< Items from nearest ancestor toward root for conditional paths. */
  size_t            weight; /**< Positive count of the target node. */
} datamunge_algorithms_FPGrowthPath;

/** @brief One actual emitted itemset and its extracted conditional base. */
typedef struct datamunge_algorithms_FPGrowthStep {
  size_t            tree;    /**< Source tree index in build order. */
  size_t            item;    /**< Last added item. */
  size_t            support; /**< Sum of its header node counts. */
  size_t            child;   /**< Index of the upcoming child build, SIZE_MAX for empty base. */
  datamunge_cvec_sz pattern; /**< Actual emitted pattern before canonical sorting. */
  const datamunge_algorithms_FPGrowthPath* base; /**< Weighted paths in source header order. */
  size_t                                   base_count; /**< Number of nonempty paths. */
} datamunge_algorithms_FPGrowthStep;

/** @brief Logical work from the actual execution, excluding capture and allocations. */
typedef struct datamunge_algorithms_FPGrowthWork {
  size_t transactions;          /**< Original basket rows. */
  size_t raw_items;             /**< Original occurrences. */
  size_t incidences;            /**< Deduplicated incidences. */
  size_t trees_built;           /**< All tree builds, including root-only trees. */
  size_t nonempty_trees;        /**< Builds containing a nonroot node. */
  size_t nodes_created;         /**< Actual nonroot node creations. */
  size_t frequency_item_visits; /**< Item visits accumulating weighted frequency. */
  size_t filter_item_visits;    /**< Visits to decide whether an item is retained. */
  size_t insert_visits;         /**< Visits to insert/update a retained node. */
  size_t reused_nodes;          /**< Insert visits that reuse an existing node. */
  size_t header_count_visits;   /**< Visits to sum support from header node lists. */
  size_t header_extract_visits; /**< Visits to extract header-node conditional paths. */
  size_t parent_hops;           /**< Nonroot ancestor appends to conditional paths. */
  size_t conditional_paths;     /**< Nonempty weighted conditional path records. */
  size_t emitted_itemsets;      /**< Actual emissions. */
  size_t emitted_items;         /**< Sum of emitted pattern lengths. */
  size_t peak_frames;           /**< Maximum active DFS frames. */
  size_t peak_live_nodes;       /**< Maximum frame-resident nodes, including roots. */
} datamunge_algorithms_FPGrowthWork;

/** @brief Optional callbacks with borrowed views valid only until the callback returns. */
typedef struct datamunge_algorithms_FPGrowthObserver {
  void* user; /**< Passed intact to each callback. */
  datamunge_status (*input)(void* user, datamunge_algorithms_Transactions transactions);
  /**< Optional raw basket callback after admission, before normalization. */
  datamunge_status (*tree)(
      void*                                    user,
      const datamunge_algorithms_FPGrowthTree* tree); /**< Build-order tree callback. */
  datamunge_status (*step)(
      void*                                    user,
      const datamunge_algorithms_FPGrowthStep* step); /**< DFS-order emission/base callback. */
  size_t max_entries; /**< Retained-history entry limit; zero disables the quota. */
} datamunge_algorithms_FPGrowthObserver;

/** @brief Owned canonical result and counters from the same execution. */
typedef struct datamunge_algorithms_FPGrowthResult {
  datamunge_algorithms_FrequentItemset*
                                    itemsets; /**< Owned cardinality-then-lexicographic itemsets. */
  size_t                            count;    /**< Number of canonical frequent itemsets. */
  datamunge_algorithms_FPGrowthWork work;     /**< Measured logical work. */
  size_t
      captured_entries; /**< Admitted retained-history entries with an observer, zero otherwise. */
} datamunge_algorithms_FPGrowthResult;

/** @brief Add entries to a running trace count without allocating.
 *  @param total Running entry count, updated on success.
 *  @param entries Additional entries to count.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_fp_growth_trace_add_entries(size_t* total, size_t entries);

/** @brief Sum one record per original basket plus all original occurrences.
 *  @param transactions Borrowed rows, preserving duplicates and empty rows.
 *  @param out Receives the checked entry count.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fp_growth_trace_base_entries(
    datamunge_algorithms_Transactions transactions,
    size_t*                           out);

/** @brief Mine positive-support patterns with iterative weighted conditional trees.
 *  @param transactions Borrowed baskets, normalized to sets during mining.
 *  @param threshold Minimum absolute support; zero retains positive-support patterns.
 *  @param observer Optional observer and quota. The quota includes raw baskets, all trees and all
 * steps.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or an observer error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fp_growth(
    datamunge_algorithms_Transactions            transactions,
    size_t                                       threshold,
    const datamunge_algorithms_FPGrowthObserver* observer,
    datamunge_algorithms_FPGrowthResult*         out);

/** @brief Release the result arrays and reset the record.
 *  @param result Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_FPGrowthResult_free(
    datamunge_algorithms_FPGrowthResult* result);

/** @brief Borrow the fixed example baskets for the lifetime of the process.
 *  @return Read-only example rows. */
DATAMUNGE_C_API datamunge_algorithms_Transactions
datamunge_algorithms_fp_growth_example_transactions(void);

/** @brief Borrow the fixed example label dictionary for the lifetime of the process.
 *  @param count Receives the number of labels.
 *  @return Read-only labels indexed by item id. */
DATAMUNGE_C_API const datamunge_text* datamunge_algorithms_fp_growth_example_labels(size_t* count);

DATAMUNGE_C_END
#endif
