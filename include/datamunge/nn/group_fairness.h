/** @file group_fairness.h
 *  @brief Binary classifier audit by group.
 *  C++: group_fairness.hpp. */
#ifndef DATAMUNGE_NN_GROUP_FAIRNESS_H
#define DATAMUNGE_NN_GROUP_FAIRNESS_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A rate or rate difference whose denominator may be absent.
 *  @par Example
 *  @code
 *  datamunge_nn_OptionalRate missing = {0};
 *  @endcode */
typedef struct datamunge_nn_OptionalRate {
  double value;   /**< Rate when defined, otherwise zero in results. */
  bool defined;   /**< Whether the rate is available. */
} datamunge_nn_OptionalRate;

/** @brief Counts and rates for one binary classifier group.
 *  @see datamunge_nn_group_fairness_rates() for an example. */
typedef struct datamunge_nn_GroupFairnessRates {
  size_t count;           /**< Number of examples. */
  size_t selected;        /**< Number predicted positive. */
  size_t positives;       /**< Number labeled positive. */
  size_t true_positives;  /**< Number labeled and predicted positive. */
  size_t false_positives; /**< Number labeled negative and predicted positive. */
  datamunge_nn_OptionalRate selection; /**< Predicted-positive fraction. */
  datamunge_nn_OptionalRate tpr;       /**< True-positive rate. */
  datamunge_nn_OptionalRate fpr;       /**< False-positive rate. */
} datamunge_nn_GroupFairnessRates;

/** @brief Absolute pairwise differences in audit rates.
 *  @see datamunge_nn_group_fairness_gaps() for an example. */
typedef struct datamunge_nn_GroupFairnessGaps {
  datamunge_nn_OptionalRate demographic_parity; /**< Absolute selection-rate difference. */
  datamunge_nn_OptionalRate tpr;                 /**< Absolute true-positive rate difference. */
  datamunge_nn_OptionalRate fpr;                 /**< Absolute false-positive rate difference. */
  datamunge_nn_OptionalRate equalized_odds;      /**< Greater conditional rate difference when both exist. */
} datamunge_nn_GroupFairnessGaps;

/** @brief Count decisions and compute group-conditioned binary classifier rates.
 *  Undefined rates are marked unavailable. Empty groups are retained.
 *  @param scores Array of count finite classifier scores.
 *  @param truth Array of count binary labels.
 *  @param groups Array of count group IDs in [0, group_count).
 *  @param count Number of observations. Inputs may be NULL when count is zero.
 *  @param group_count Positive number of groups.
 *  @param threshold Finite inclusive threshold for predicting positive.
 *  @param result Array of group_count results disjoint from the inputs. Discard on error.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  datamunge_nn_GroupFairnessRates group[2];
 *  datamunge_nn_group_fairness_rates((double[]){.8,.3}, (int[]){1,0}, (int[]){0,1}, 2, 2, .5, group);
 *  // group[0].selection.value == 1, group[1].selection.value == 0
 *  @endcode
 *  @par References
 *  - Hardt, Price and Srebro (2016), Equality of Opportunity in Supervised Learning.
 *    https://arxiv.org/abs/1610.02413
 *  @see datamunge_nn_group_fairness_gaps() */
DATAMUNGE_C_API datamunge_status datamunge_nn_group_fairness_rates(
    const double* scores, const int* truth, const int* groups, size_t count,
    int group_count, double threshold, datamunge_nn_GroupFairnessRates* result);

/** @brief Compare rates of two groups, propagating unavailable rates.
 *  @param first First group rates.
 *  @param second Second group rates.
 *  @return Absolute gaps and their availability.
 *  @par Example
 *  @code
 *  datamunge_nn_GroupFairnessRates a = {.selection = {0.75, true}};
 *  datamunge_nn_GroupFairnessRates b = {.selection = {0.25, true}};
 *  datamunge_nn_GroupFairnessGaps gaps = datamunge_nn_group_fairness_gaps(a, b);
 *  // gaps.demographic_parity.value == 0.5, gaps.equalized_odds.defined == false
 *  @endcode */
DATAMUNGE_C_API datamunge_nn_GroupFairnessGaps datamunge_nn_group_fairness_gaps(
    datamunge_nn_GroupFairnessRates first, datamunge_nn_GroupFairnessRates second);

DATAMUNGE_C_END
#endif
