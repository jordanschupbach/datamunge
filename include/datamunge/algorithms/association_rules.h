/** @file association_rules.h
 *  @brief Apriori, association rules, and transaction encoding (C++: association_rules.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_ASSOCIATION_RULES_H
#define DATAMUNGE_ALGORITHMS_ASSOCIATION_RULES_H

#include <datamunge/algorithms/eclat.h>
#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief One actual Apriori level, including joins discarded by pruning. */
typedef struct datamunge_algorithms_AprioriLevel {
  size_t k;          /**< Itemset width. */
  size_t joined;     /**< Number of higher-width joins, or observed singletons at width one. */
  size_t candidates; /**< Candidates after pruning. */
  size_t frequent;   /**< Candidates meeting support. */
} datamunge_algorithms_AprioriLevel;

/** @brief Canonical itemsets and level counts from one Apriori run. */
typedef struct datamunge_algorithms_AprioriResult {
  datamunge_algorithms_FrequentItemset* itemsets;    /**< Owned size-then-lexicographic itemsets. */
  size_t                                count;       /**< Number of frequent itemsets. */
  datamunge_algorithms_AprioriLevel*    levels;      /**< Owned counts in ascending width order. */
  size_t                                level_count; /**< Number of levels, including width one. */
} datamunge_algorithms_AprioriResult;

/** @brief Mine using a prefix join and downward-closure pruning.
 *  @param transactions Borrowed baskets, deduplicated within each row.
 *  @param threshold Absolute support threshold, including zero.
 *  @param out Receives the owned output on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_apriori(
    datamunge_algorithms_Transactions   transactions,
    size_t                              threshold,
    datamunge_algorithms_AprioriResult* out);

/** @brief Release Apriori output and clear the record.
 *  @param result Owned output or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_AprioriResult_free(
    datamunge_algorithms_AprioriResult* result);

/** @brief Borrowed itemset and support supplied to an association-rule operation. */
typedef struct datamunge_algorithms_ItemsetSupport {
  datamunge_cvec_sz items;   /**< Borrowed item sequence. */
  size_t            support; /**< Number of supporting transactions. */
} datamunge_algorithms_ItemsetSupport;

/** @brief One scored rule. Output views are owned by a RuleList. */
typedef struct datamunge_algorithms_AssociationRule {
  datamunge_cvec_sz antecedent; /**< Left-hand item sequence. */
  datamunge_cvec_sz consequent; /**< Right-hand item sequence. */
  size_t            support;    /**< Full itemset support. */
  double            confidence; /**< Full support divided by antecedent support. */
  double            lift;       /**< Confidence divided by consequent prevalence when present. */
} datamunge_algorithms_AssociationRule;

/** @brief Owned rules in descending confidence, then lexicographic order. */
typedef struct datamunge_algorithms_RuleList {
  datamunge_algorithms_AssociationRule* rules; /**< Contiguous owned rule records. */
  size_t                                count; /**< Number of rules. */
} datamunge_algorithms_RuleList;

/** @brief Enumerate nonempty proper antecedent subsets and score their supported rules.
 *  @param frequent Borrowed itemsets in input order. Repeated support keys use the last supplied
 * count.
 *  @param count Number of input itemsets.
 *  @param transactions Original transaction count for relative prevalence.
 *  @param min_confidence Inclusive threshold.
 *  @param out Receives the owned rule list on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR if a mask or buffer would overflow, or
 * DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_association_rules(
    const datamunge_algorithms_ItemsetSupport* frequent,
    size_t                                     count,
    size_t                                     transactions,
    double                                     min_confidence,
    datamunge_algorithms_RuleList*             out);

/** @brief Release owned rules and clear their parent result.
 *  @param list Result to release, or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_RuleList_free(datamunge_algorithms_RuleList* list);

/** @brief Subtract the best supported proper-antecedent confidence from each supplied rule's
 * confidence.
 *  @param rules Borrowed rules in output order.
 *  @param rule_count Number of rules.
 *  @param frequent Borrowed itemsets and support, with last duplicate winning.
 *  @param count Number of support entries.
 *  @param transactions Support of the empty antecedent.
 *  @param out Caller buffer for rule_count scores.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rule_improvements(
    const datamunge_algorithms_AssociationRule* rules,
    size_t                                      rule_count,
    const datamunge_algorithms_ItemsetSupport*  frequent,
    size_t                                      count,
    size_t                                      transactions,
    double*                                     out);

/** @brief Supply one cell as length-delimited text, in source table row-major order.
 *  @param user Caller context.
 *  @param row Source row index.
 *  @param column Requested column index.
 *  @param value Resulting byte view, valid until the next read.
 *  @param present Receives whether the cell is non-null.
 *  @return DATAMUNGE_OK or a callback error. */
typedef datamunge_status (*datamunge_algorithms_TransactionCell)(
    void*           user,
    size_t          row,
    size_t          column,
    datamunge_text* value,
    bool*           present);

/** @brief Owned encoded rows and first-appearance-ordered item labels. */
typedef struct datamunge_algorithms_TransactionData {
  datamunge_cvec_sz* rows; /**< Row views over owned, sorted item ids, including duplicate ids. */
  size_t             row_count;   /**< Number of original rows. */
  size_t*            items;       /**< Owner of all row-view storage. */
  datamunge_text*    labels;      /**< Owned labels, one per assigned id. */
  size_t             label_count; /**< Number of labels. */
} datamunge_algorithms_TransactionData;

/** @brief Encode each present column=value cell and sort ids in each row.
 *  @param rows Number of original rows.
 *  @param columns Borrowed column names in requested order.
 *  @param count Number of requested columns.
 *  @param read Callback providing the textual form of cells.
 *  @param user Callback context.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_encode_transactions(
    size_t                                rows,
    const datamunge_text*                 columns,
    size_t                                count,
    datamunge_algorithms_TransactionCell  read,
    void*                                 user,
    datamunge_algorithms_TransactionData* out);

/** @brief Release encoded transactions and labels and reset the result.
 *  @param data Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_TransactionData_free(
    datamunge_algorithms_TransactionData* data);

/** @brief Render an item sequence as comma-separated labels enclosed in braces.
 *  @param items Borrowed item ids in display order.
 *  @param labels Borrowed label dictionary.
 *  @param count Number of available labels.
 *  @param out Receives owned text, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itemset_label(
    datamunge_cvec_sz     items,
    const datamunge_text* labels,
    size_t                count,
    datamunge_text*       out);

DATAMUNGE_C_END
#endif
