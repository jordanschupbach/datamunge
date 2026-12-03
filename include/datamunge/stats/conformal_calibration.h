/** @file conformal_calibration.h
 *  @brief Jackknife+, CV+ and weighted split-conformal calibration.
 *
 *  C++: datamunge/stats/conformal_calibration.hpp wraps this API.
 *
 *  References:
 *  - R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani (2021), Predictive inference
 *    with the jackknife+, https://doi.org/10.1214/20-AOS1965
 *  - R. J. Tibshirani, R. F. Barber, E. J. Candès and A. Ramdas (2019), Conformal prediction
 *    under covariate shift, https://arxiv.org/abs/1904.06019
 */
#ifndef DATAMUNGE_STATS_CONFORMAL_CALIBRATION_H
#define DATAMUNGE_STATS_CONFORMAL_CALIBRATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Predictions made by one fold-excluded fit, returned by a learner callback.
 *
 *  The callback allocates both arrays with datamunge_alloc(); the library takes ownership and
 *  releases them, also when it rejects them. */
typedef struct datamunge_stats_ConformalFoldPredictions {
  double* held_out;        /**< One prediction per held-out row, in the requested order. */
  size_t held_out_size;    /**< Number of held-out predictions. */
  double* test_points;     /**< Predictions for the target points, same order in every fold. */
  size_t test_points_size; /**< Number of target points (the same in every fold, at least 1). */
} datamunge_stats_ConformalFoldPredictions;

/** @brief Learner callback: fit on @p training rows, predict @p held_out rows and the targets.
 *  @param training Training row indices, ascending.
 *  @param held_out Held-out row indices, ascending.
 *  @param out Zero-initialised; receives the predictions (see datamunge_stats_ConformalFoldPredictions).
 *  @param userdata The pointer passed to the calibration function.
 *  @return DATAMUNGE_OK, or a failure (with datamunge_error()) that stops the calibration. */
typedef datamunge_status (*datamunge_stats_ConformalFoldPredict)(datamunge_cvec_sz training, datamunge_cvec_sz held_out,
                                                                 datamunge_stats_ConformalFoldPredictions* out,
                                                                 void* userdata);

/** @brief One prediction interval; endpoints may be infinite. */
typedef struct datamunge_stats_PredictionInterval {
  double lower; /**< Lower endpoint. */
  double upper; /**< Upper endpoint. */
} datamunge_stats_PredictionInterval;

/** @brief CV+ prediction intervals from held-out residuals and fold-specific predictions.
 *
 *  Fits once per fold (in first-occurrence label order) and uses the same fit for the excluded
 *  rows and each target. Finite-sample ranks are floor(alpha (n + 1)) and n + 1 minus that,
 *  from the smallest value; a rank of zero gives (-inf, +inf).
 *  @param truth Finite responses in row order.
 *  @param fold One label per row, at least two distinct labels.
 *  @param fit_predict The learner (non-NULL).
 *  @param userdata Passed to @p fit_predict.
 *  @param alpha Tail parameter in (0, 0.5) (the C++ default is 0.1).
 *  @param intervals Receives one interval per target point, released with datamunge_free().
 *  @param count Receives the number of intervals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid input, fold design or
 *          predictions; DATAMUNGE_NO_MEMORY; or the learner's failure. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cv_plus_intervals(datamunge_cvec_f64 truth, datamunge_cvec_sz fold,
                                                                   datamunge_stats_ConformalFoldPredict fit_predict,
                                                                   void* userdata, double alpha,
                                                                   datamunge_stats_PredictionInterval** intervals,
                                                                   size_t* count);

/** @brief Jackknife+ intervals: CV+ with one row per fold (the learner is called once per
 *         left-out row, in row order).
 *  @param truth At least two finite responses.
 *  @param fit_predict The learner (non-NULL).
 *  @param userdata Passed to @p fit_predict.
 *  @param alpha Tail parameter in (0, 0.5).
 *  @param intervals Receives one interval per target point, released with datamunge_free().
 *  @param count Receives the number of intervals.
 *  @return As datamunge_stats_cv_plus_intervals(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_plus_intervals(datamunge_cvec_f64 truth,
                                                                          datamunge_stats_ConformalFoldPredict fit_predict,
                                                                          void* userdata, double alpha,
                                                                          datamunge_stats_PredictionInterval** intervals,
                                                                          size_t* count);

/** @brief Reusable calibration scores for split conformal prediction under covariate shift (opaque). */
typedef struct datamunge_stats_WeightedConformalCalibration datamunge_stats_WeightedConformalCalibration;

/** @brief Pairs calibration scores with likelihood-ratio weights and sorts them once.
 *  @param scores Nonempty finite scores.
 *  @param calibration_weights Same-length finite nonnegative weights.
 *  @param out Receives the calibration, released with datamunge_stats_WeightedConformalCalibration_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_WeightedConformalCalibration_create(
    datamunge_cvec_f64 scores, datamunge_cvec_f64 calibration_weights, datamunge_stats_WeightedConformalCalibration** out);

/** @brief Copies a calibration.
 *  @param calibration The source.
 *  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_WeightedConformalCalibration_clone(
    const datamunge_stats_WeightedConformalCalibration* calibration, datamunge_stats_WeightedConformalCalibration** out);

/** @brief Releases a calibration (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_WeightedConformalCalibration_free(datamunge_stats_WeightedConformalCalibration* calibration);

/** @brief Weighted upper quantile with the test weight placed at +inf.
 *  @param calibration The calibration.
 *  @param test_weight Finite nonnegative likelihood ratio on the calibration weight scale.
 *  @param alpha Miscoverage in (0, 1) (the C++ default is 0.1).
 *  @param threshold Receives the smallest score reaching the required mass, or +inf.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an invalid level, test weight or
 *          zero combined mass. */
DATAMUNGE_C_API datamunge_status datamunge_stats_WeightedConformalCalibration_threshold(
    const datamunge_stats_WeightedConformalCalibration* calibration, double test_weight, double alpha, double* threshold);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONFORMAL_CALIBRATION_H */
