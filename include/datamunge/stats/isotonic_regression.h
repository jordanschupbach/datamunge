/** @file isotonic_regression.h
 *  @brief Weighted isotonic (monotone) regression by pool-adjacent-violators, with step
 *         prediction.
 *
 *  C++: datamunge/stats/isotonic_regression.hpp wraps this API.
 *
 *  Reference: Barlow, Bartholomew, Bremner and Brunk (1972), Statistical Inference under Order
 *  Restrictions, Wiley.
 */
#ifndef DATAMUNGE_STATS_ISOTONIC_REGRESSION_H
#define DATAMUNGE_STATS_ISOTONIC_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Required order of the fitted levels. */
typedef enum datamunge_stats_IsotonicDirection {
  DATAMUNGE_STATS_ISOTONIC_INCREASING = 0, /**< Nondecreasing fitted levels. */
  DATAMUNGE_STATS_ISOTONIC_DECREASING = 1  /**< Nonincreasing fitted levels. */
} datamunge_stats_IsotonicDirection;

/** @brief One constant block of the fitted step function. */
typedef struct datamunge_stats_IsotonicBlock {
  double first_x;      /**< Smallest predictor pooled in the block. */
  double last_x;       /**< Largest predictor pooled in the block. */
  double level;        /**< Weighted mean of the pooled responses. */
  size_t observations; /**< Number of input rows in the block. */
} datamunge_stats_IsotonicBlock;

/** @brief A fitted model. Release with datamunge_stats_IsotonicModel_free(). */
typedef struct datamunge_stats_IsotonicModel {
  datamunge_stats_IsotonicBlock* blocks; /**< Blocks in ascending predictor order (adjacent levels differ). */
  size_t block_count;                    /**< Number of blocks. */
  double* fitted;                        /**< Level of every input observation, in input order. */
  size_t fitted_count;                   /**< Number of observations. */
} datamunge_stats_IsotonicModel;

/** @brief Fits a weighted isotonic regression of @p response on @p x.
 *  @param x Finite predictors.  @param response Finite responses.  @param n Rows (positive).
 *  @param direction Required order.  @param weights Positive finite weights, or NULL for unit weights.
 *  @param weight_count n, or 0 for unit weights.  @param out Receives the model.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("isotonic regression: invalid data, weights or
 *          direction") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_isotonic(const double* x, const double* response, size_t n,
                                                              datamunge_stats_IsotonicDirection direction,
                                                              const double* weights, size_t weight_count,
                                                              datamunge_stats_IsotonicModel* out);

/** @brief Releases the arrays of @p model (accepts NULL) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_IsotonicModel_free(datamunge_stats_IsotonicModel* model);

/** @brief Level of the last block starting at or below @p x (the first block below its start).
 *  @param blocks Blocks in ascending first_x order.  @param count Their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (non-finite query) or DATAMUNGE_LOGIC_ERROR (no blocks). */
DATAMUNGE_C_API datamunge_status datamunge_stats_isotonic_predict(const datamunge_stats_IsotonicBlock* blocks,
                                                                  size_t count, double x, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ISOTONIC_REGRESSION_H */
