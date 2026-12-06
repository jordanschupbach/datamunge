/** @file logitboost_study.h
 *  @brief Native diagonal classification fixture and fixed held-out Iris study.
 *
 *  C++: datamunge/algorithms/logitboost_study.hpp wraps these functions. */
#ifndef DATAMUNGE_ALGORITHMS_LOGITBOOST_STUDY_H
#define DATAMUNGE_ALGORITHMS_LOGITBOOST_STUDY_H

#include <datamunge/algorithms/logitboost.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Owned labeled observations with exactly two features per row. */
typedef struct datamunge_algorithms_LogitBoostData {
  double* features; /**< Row-major array of feature pairs. */
  int*    labels;   /**< Binary label for each row. */
  size_t  rows;     /**< Number of retained rows. */
} datamunge_algorithms_LogitBoostData;

/** @brief Release the owned observation arrays and clear the result. @param data Result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_LogitBoostData_free(
    datamunge_algorithms_LogitBoostData* data);

/** @brief Supply one coordinate in [-3, 3].
 *  @param context Caller context.
 *  @param out Receives the coordinate.
 *  @return DATAMUNGE_OK to continue, or an error to abort. */
typedef datamunge_status (*datamunge_algorithms_LogitBoostCoordinate)(void* context, double* out);

/** @brief Generate 300 candidate pairs, retaining pairs with abs(x+y) at least 0.3.
 *  @param seed Seed for the native MT19937-64 and uniform sampler when draw is NULL.
 *  @param draw Optional override for individual coordinate draws, called in pair order.
 *  @param context Caller context.
 *  @param out Receives owned retained features and 0/1 labels. Release with
 * datamunge_algorithms_LogitBoostData_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an out-of-range draw, DATAMUNGE_NO_MEMORY,
 *          or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logitboost_diagonal_data(
    uint64_t                                  seed,
    datamunge_algorithms_LogitBoostCoordinate draw,
    void*                                     context,
    datamunge_algorithms_LogitBoostData*      out);

/** @brief Owned result of the fixed binary Iris study. */
typedef struct datamunge_algorithms_LogitBoostIrisStudy {
  datamunge_algorithms_LogitBoostData training; /**< 80 training rows in observation order. */
  datamunge_algorithms_LogitBoostData testing;  /**< 20 holdout rows in observation order. */
  datamunge_algorithms_LogitBoostModel
          model;         /**< Model fitted in 40 rounds using training rows only. */
  int*    predictions;   /**< Binary labels predicted for the test rows. */
  double* probabilities; /**< Fitted probabilities for the test rows. */
} datamunge_algorithms_LogitBoostIrisStudy;

/** @brief Fit and evaluate the fixed study on petal measurements of versicolor and virginica.
 *
 *  The holdout uses every fifth observation within each species beginning with its first row.
 *  Label 0 is versicolor, label 1 virginica. No tuning uses the holdout.
 *  @param out Receives the complete owned study. Release with
 * datamunge_algorithms_LogitBoostIrisStudy_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or a trainer or predictor error. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_logitboost_iris_study(datamunge_algorithms_LogitBoostIrisStudy* out);

/** @brief Release the owned splits, fitted model, and test results. @param study Result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_LogitBoostIrisStudy_free(
    datamunge_algorithms_LogitBoostIrisStudy* study);

DATAMUNGE_C_END
#endif
