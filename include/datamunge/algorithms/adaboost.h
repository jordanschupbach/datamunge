/** @file adaboost.h
 *  @brief AdaBoost.M1: adaptive boosting of decision stumps into a binary classifier.
 *
 *  Each round fits the minimum weighted-error decision stump, gives it the vote
 *  alpha = 0.5 ln((1 - eps) / eps), reweights the examples and renormalizes. Training stops
 *  early on a perfect stump (eps < 1e-12, vote capped through that floor) or on a stump that
 *  does not beat chance (eps >= 0.5).
 *
 *  C++: datamunge/algorithms/adaboost.hpp wraps this API (datamunge::algorithms::adaboost_train).
 *
 *  Reference: Freund and Schapire (1997), A decision-theoretic generalization of on-line
 *  learning and an application to boosting.
 */
#ifndef DATAMUNGE_ALGORITHMS_ADABOOST_H
#define DATAMUNGE_ALGORITHMS_ADABOOST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A decision stump: threshold one feature, predict +1 or -1, with an ensemble vote. */
typedef struct datamunge_algorithms_DecisionStump {
  size_t feature;   /**< Feature index tested. */
  double threshold; /**< Split point. */
  int polarity;     /**< Predicted label when x[feature] <= threshold; -polarity otherwise. */
  double alpha;     /**< Vote weight in the ensemble. */
} datamunge_algorithms_DecisionStump;

/** @brief A trained ensemble. Release the arrays with datamunge_algorithms_AdaBoostModel_free(). */
typedef struct datamunge_algorithms_AdaBoostModel {
  datamunge_algorithms_DecisionStump* stumps; /**< Weak learners in training order. */
  double* training_error;                     /**< Ensemble 0/1 training error after each round. */
  double* weak_error;                         /**< Weighted error of each weak learner. */
  size_t rounds;                              /**< Length of each of the three arrays. */
} datamunge_algorithms_AdaBoostModel;

/** @brief Raw +1/-1 prediction of one stump, ignoring alpha (no bounds check).
 *  @param stump The stump.
 *  @param x Feature vector with more than stump->feature elements.
 *  @return polarity when x[feature] <= threshold, else -polarity. */
DATAMUNGE_C_INLINE int datamunge_algorithms_DecisionStump_classify(const datamunge_algorithms_DecisionStump* stump,
                                                                   const double* x) {
  return (x[stump->feature] <= stump->threshold) ? stump->polarity : -stump->polarity;
}

/** @brief Best weighted-error decision stump for the given example weights (one boosting step).
 *
 *  Each feature's examples are sorted once (stable, so equal values keep row order) and the
 *  thresholds swept in increasing order: O(n log n) per feature.
 *  @param features Row-major rows x cols matrix without NaN predictors.
 *  @param rows Number of examples (at least 1 when cols > 0).
 *  @param cols Number of features.
 *  @param labels Labels; positive counts as +1.
 *  @param weights Example weights.
 *  @param out Receives the best stump (alpha 0).
 *  @param best_error Receives its weighted error (+inf when cols is 0).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a NaN predictor,
 *          DATAMUNGE_LENGTH_ERROR for an oversized design, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaboost_train_stump(const double* features, size_t rows,
                                                                           size_t cols, const int* labels,
                                                                           const double* weights,
                                                                           datamunge_algorithms_DecisionStump* out,
                                                                           double* best_error);

/** @brief Trains an AdaBoost.M1 ensemble of decision stumps.
 *
 *  Example weights start uniform. Candidate thresholds per feature are one below the minimum,
 *  midpoints between consecutive distinct values, and the maximum; ties keep the first stump
 *  (by feature, threshold, then polarity +1 before -1). Equal feature values are visited in
 *  row order.
 *  @param features Row-major rows x cols design matrix without NaN predictors (may be NULL when rows is 0).
 *  @param rows Number of examples.
 *  @param cols Number of features.
 *  @param labels Labels, +1 or -1 (positive counts as +1).
 *  @param label_count Number of labels; must equal rows.
 *  @param num_rounds Maximum number of boosting rounds.
 *  @param out Receives the model (zeroed on failure); release with datamunge_algorithms_AdaBoostModel_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a label count mismatch or a NaN predictor,
 *          DATAMUNGE_LENGTH_ERROR for an oversized design, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaboost_train(const double* features, size_t rows, size_t cols,
                                                                     const int* labels, size_t label_count,
                                                                     size_t num_rounds,
                                                                     datamunge_algorithms_AdaBoostModel* out);

/** @brief Raw weighted vote sum_t alpha_t h_t(x) of a stump list.
 *  @param stumps The stumps.
 *  @param count Number of stumps.
 *  @param x Feature vector.
 *  @param x_size Its length.
 *  @param out Receives the vote.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE ("adaboost: feature index out of range")
 *          when a stump tests a feature >= x_size. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaboost_margin(const datamunge_algorithms_DecisionStump* stumps,
                                                                      size_t count, const double* x, size_t x_size,
                                                                      double* out);

/** @brief Predicts +1 (margin >= 0) or -1.
 *  @param stumps The stumps.
 *  @param count Number of stumps.
 *  @param x Feature vector.
 *  @param x_size Its length.
 *  @param out Receives +1 or -1.
 *  @return As datamunge_algorithms_adaboost_margin(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adaboost_predict(const datamunge_algorithms_DecisionStump* stumps,
                                                                       size_t count, const double* x, size_t x_size,
                                                                       int* out);

/** @brief Releases a model's arrays and zeroes it (NULL is accepted).
 *  @param model The model. */
DATAMUNGE_C_API void datamunge_algorithms_AdaBoostModel_free(datamunge_algorithms_AdaBoostModel* model);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ADABOOST_H */
