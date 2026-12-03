/** @file line_regression.h
 *  @brief Robust median-slope lines (Theil-Sen, Siegel's repeated median) and Deming
 *         errors-in-variables regression.
 *
 *  C++: datamunge/stats/line_regression.hpp wraps this API.
 *
 *  References: Sen (1968), JASA 63; Siegel (1982), Biometrika 69; Deming (1943), Statistical
 *  Adjustment of Data.
 */
#ifndef DATAMUNGE_STATS_LINE_REGRESSION_H
#define DATAMUNGE_STATS_LINE_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Intercept and slope of a fitted line. */
typedef struct datamunge_stats_LineCoefficients {
  double intercept; /**< Fitted value at predictor zero. */
  double slope;     /**< Change in response per unit predictor. */
} datamunge_stats_LineCoefficients;

/** @brief A Deming line in point-direction form, plus coefficients when representable. */
typedef struct datamunge_stats_DemingLine {
  double center_x;                               /**< Mean of the predictor measurements. */
  double center_y;                               /**< Mean of the response measurements. */
  double direction_x;                            /**< Nonnegative predictor component of the unit direction. */
  double direction_y;                            /**< Signed response component. */
  int has_coefficients;                          /**< Whether coefficients is set. */
  datamunge_stats_LineCoefficients coefficients; /**< Intercept and slope (nonvertical, finite lines). */
} datamunge_stats_DemingLine;

/** @brief Theil-Sen line: median pairwise slope, median residual intercept.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (fewer than two finite pairs, constant
 *          predictor), DATAMUNGE_OVERFLOW (unrepresentable slope or intercept) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_theil_sen_regression(const double* x, const double* y, size_t n,
                                                                      datamunge_stats_LineCoefficients* out);

/** @brief Siegel's repeated-median line.
 *  @return As datamunge_stats_theil_sen_regression(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_repeated_median_regression(const double* x, const double* y, size_t n,
                                                                            datamunge_stats_LineCoefficients* out);

/** @brief Deming regression with error variance ratio var(y error) / var(x error).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_DOMAIN_ERROR
 *          (identical measurements or tied principal directions). */
DATAMUNGE_C_API datamunge_status datamunge_stats_deming_regression(const double* x, const double* y, size_t n,
                                                                   double error_variance_ratio,
                                                                   datamunge_stats_DemingLine* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LINE_REGRESSION_H */
